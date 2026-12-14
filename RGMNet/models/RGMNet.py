"""RGMNet: grouped residual convolutions, graph attention and shared Mamba1.
The model definitions preserve the supplied 15 s runner, including registered
alternate heads and ablation options, for checkpoint compatibility.
"""
from typing import Optional
from importlib import import_module
import torch
from torch import nn
from torch.nn import functional as F

def resolve_mamba1():
    """Resolve Mamba (Mamba1) from installed mamba_ssm across common module layouts."""
    candidates = [
        ("mamba_ssm.modules.mamba_simple", "Mamba"),
        ("mamba_ssm", "Mamba"),
    ]
    last_err = None
    for mod_name, attr in candidates:
        try:
            mod = import_module(mod_name)
            cls = getattr(mod, attr)
            return cls
        except Exception as e:
            last_err = e
    raise ImportError(
        "Unable to import Mamba (Mamba1) from installed mamba_ssm. "
        "Please verify mamba_ssm is installed in the active environment."
    ) from last_err


def convert_bn_to_gn(module: torch.nn.Module, gn_groups: int = 8) -> torch.nn.Module:
    """Recursively replace BatchNorm layers with GroupNorm for better domain robustness."""
    for name, child in list(module.named_children()):
        convert_bn_to_gn(child, gn_groups=gn_groups)
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            c = int(child.num_features)
            g = int(min(max(1, gn_groups), c))
            setattr(module, name, nn.GroupNorm(g, c, affine=True))
    return module


def safe_neg_inf_like(t: torch.Tensor) -> torch.Tensor:
    return torch.tensor(torch.finfo(t.dtype).min, device=t.device, dtype=t.dtype)


def build_adj_matrix(adj_kind: str, n: int = 22, k: int = 2) -> torch.Tensor:
    A = torch.zeros((n, n), dtype=torch.float32)
    if adj_kind == "full":
        A[:] = 1.0
    elif adj_kind == "chain":
        for i in range(n):
            A[i, i] = 1.0
            if i-1 >= 0: A[i, i-1] = 1.0
            if i+1 < n: A[i, i+1] = 1.0
    elif adj_kind == "k2":
        for i in range(n):
            for j in range(max(0, i-k), min(n, i+k+1)):
                A[i, j] = 1.0
    else:
        raise ValueError(f"Unknown adj_kind: {adj_kind}")
    return A


def apply_dropedge(adj: torch.Tensor, p: float) -> torch.Tensor:
    """
    DropEdge on an undirected adjacency matrix. Keeps diagonal.
    adj: (N,N) float/bool with 1 for edges.
    p: drop probability in [0,1).
    """
    if p <= 0:
        return adj
    A = adj.clone()
    N = A.size(0)
    A.fill_diagonal_(1.0)

    device = A.device
    rnd = torch.rand((N, N), device=device)
    iu = torch.triu(torch.ones((N, N), device=device, dtype=torch.bool), diagonal=1)
    edge_mask = (A > 0) & iu
    drop = (rnd < p) & edge_mask

    A[drop] = 0.0
    # symmetrize and keep diagonal
    A = torch.triu(A, diagonal=0)
    A = A + A.transpose(0, 1) - torch.diag(torch.diag(A))
    A.fill_diagonal_(1.0)
    return A


class GroupBasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 22, stride_t: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=(1, stride_t), padding=1, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.down = None
        if in_ch != out_ch or stride_t != 1:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=(1, stride_t), padding=0, groups=groups, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(identity)
        out = F.relu(out + identity, inplace=True)
        return out


class DenseGATLayer(nn.Module):
    def __init__(self, din: int, d_head: int, heads: int = 4, concat: bool = True, dropout: float = 0.0, leaky: float = 0.2):
        super().__init__()
        self.din, self.d_head, self.heads, self.concat = din, d_head, heads, concat
        self.dropout = nn.Dropout(p=dropout)
        self.leaky = leaky
        self.W = nn.Parameter(torch.empty(heads, din, d_head))
        self.a_src = nn.Parameter(torch.empty(heads, d_head))
        self.a_dst = nn.Parameter(torch.empty(heads, d_head))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(-1))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(-1))

    def forward(self, h: torch.Tensor, adj: torch.Tensor, node_mask: Optional[torch.Tensor] = None,
                log_adj: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = h.shape
        Wh = torch.einsum("h d k, b n d -> b h n k", self.W, h)
        src = torch.einsum("b h n k, h k -> b h n", Wh, self.a_src)
        dst = torch.einsum("b h n k, h k -> b h n", Wh, self.a_dst)
        e = F.leaky_relu(src.unsqueeze(-1) + dst.unsqueeze(-2), negative_slope=self.leaky)

        mask = (adj > 0).unsqueeze(0).unsqueeze(0)  # (1,1,N,N)
        if node_mask is not None:
            nm = (node_mask > 0).unsqueeze(1)          # (B,1,N)
            pair = nm.unsqueeze(-1) & nm.unsqueeze(-2)  # (B,1,N,N)
            mask = mask & pair

        if log_adj is None:
            # Preserve the original fixed-graph calculation exactly.
            neg_inf = safe_neg_inf_like(e)
            e = e.masked_fill(~mask, neg_inf)
            alpha = F.softmax(e, dim=-1)
        else:
            # log_adj = log(sigmoid(M)); differentiable weighted attention.
            # FP32 normalization for numerical stability under AMP.
            e = e.float() + log_adj.float()[None, None, :, :]
            e = e.masked_fill(~mask, torch.finfo(e.dtype).min)
            alpha = F.softmax(e, dim=-1)
            # Invalid/padded query rows must contribute zero messages.
            alpha = alpha.masked_fill(~mask, 0.0).to(Wh.dtype)
        alpha = self.dropout(alpha)
        out = torch.einsum("b h i j, b h j k -> b h i k", alpha, Wh)

        if self.concat:
            out = out.permute(0, 2, 1, 3).contiguous().view(B, N, self.heads * self.d_head)
        else:
            out = out.mean(dim=1)
        return out


class MaskedAttnPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 64, dropout: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(inplace=True), nn.Dropout(p=dropout), nn.Linear(hidden, 1)
        )

    def forward(self, h: torch.Tensor, node_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        score = self.mlp(h).squeeze(-1)
        if node_mask is not None:
            neg_inf = safe_neg_inf_like(score)
            score = score.masked_fill(node_mask <= 0, neg_inf)
        alpha = F.softmax(score, dim=-1)
        return torch.einsum("b n, b n d -> b d", alpha, h)


class SharedMamba1Branch(nn.Module):
    """Shared temporal branch using Mamba1 sequence mixer.

    Input:  (N, C, T)
    Output: (N, C, T)
    """
    def __init__(self, c_in: int, temp_dim: int = 64, d_state: int = 16, d_conv: int = 3,
                 expand: int = 2, proj_dropout: float = 0.0, use_fast_path: bool = True):
        super().__init__()
        self.in_proj = nn.Linear(c_in, temp_dim) if temp_dim != c_in else nn.Identity()
        self.out_proj = nn.Linear(temp_dim, c_in) if temp_dim != c_in else nn.Identity()
        self.drop = nn.Dropout(p=proj_dropout)
        Mamba1Cls = resolve_mamba1()
        kwargs = dict(d_model=temp_dim)
        import inspect
        sig = inspect.signature(Mamba1Cls.__init__)
        supported = set(sig.parameters.keys())
        optional = {
            "d_state": d_state,
            "d_conv": d_conv,
            "expand": expand,
            "use_fast_path": use_fast_path,
        }
        for k, v in optional.items():
            if k in supported:
                kwargs[k] = v
        self.mixer = Mamba1Cls(**kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T) -> Mamba expects (N, T, C)
        x = x.transpose(1, 2).contiguous()
        x = self.in_proj(x).contiguous()
        x = self.drop(x)
        x = self.mixer(x).contiguous()
        x = self.drop(x)
        x = self.out_proj(x).contiguous()
        return x.transpose(1, 2).contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)
        out = self.drop(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.drop(out)
        return F.relu(out + identity, inplace=True)


class TemporalConvNet(nn.Module):
    def __init__(self, channels: int, blocks: int = 3, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        ds = [2 ** i for i in range(max(1, blocks))]
        self.net = nn.Sequential(*[TemporalBlock(channels, kernel_size=kernel_size, dilation=d, dropout=dropout) for d in ds])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GroupResNetGAT(nn.Module):
    def __init__(self, w: int = 8, c2: int = 16, token_dim: int = 64, gat_heads: int = 4,
                 dropout: float = 0.5, adj_kind: str = "k2", adj_k: int = 2, head_mode: str = "cosine", cos_scale: float = 16.0, pad_to: int = 22,
                 dropedge: float = 0.2, tcn_blocks: int = 3, tcn_kernel: int = 3, tcn_dropout: float = 0.1,
                 temp_branch: str = "tcn", temp_dim: int = 64, mamba1_d_state: int = 16, mamba1_d_conv: int = 3,
                 mamba1_expand: int = 2, mamba1_proj_dropout: float = 0.0,
                 mamba1_use_fast_path: bool = True,
                 mid_temp_dim: int = 32, mid_mamba1_d_state: int = 8, mid_mamba1_d_conv: int = 3,
                 mid_mamba1_expand: int = 2, mid_mamba1_proj_dropout: float = 0.0,
                 mid_mamba1_use_fast_path: bool = True, mid_alpha: float = 0.2):
        super().__init__()
        self.pad_to = pad_to
        self.dropedge = float(dropedge)
        self.temp_branch = str(temp_branch)
        self.mid_alpha = float(mid_alpha)
        self.input_layout = "legacy"  # original H,W routing; tf transposes raw (T,F) to (F,T)

        self.stem = nn.Sequential(
            nn.Conv2d(pad_to, pad_to*w, 3, stride=(1,2), padding=1, groups=pad_to, bias=False),
            nn.BatchNorm2d(pad_to*w),
            nn.ReLU(inplace=True),
        )
        ch1 = pad_to*w
        self.stage1 = nn.Sequential(
            GroupBasicBlock(ch1, ch1, groups=pad_to, stride_t=1),
            GroupBasicBlock(ch1, ch1, groups=pad_to, stride_t=1),
        )
        ch2 = pad_to*c2
        self.stage2_0 = GroupBasicBlock(ch1, ch2, groups=pad_to, stride_t=2)
        self.stage2_1 = GroupBasicBlock(ch2, ch2, groups=pad_to, stride_t=1)

        self.token_fc = nn.Linear(c2, token_dim)

        self.adj_kind = adj_kind
        if adj_kind == "learnable":
            # All pairs are candidates; DropEdge acts on this binary support only.
            A = build_adj_matrix("full", n=pad_to)
            # Both GAT layers share M. Zero logits => all weights initially 0.5.
            self.adj_logits = nn.Parameter(torch.zeros(pad_to, pad_to))
        else:
            A = build_adj_matrix(adj_kind, n=pad_to, k=adj_k)
            self.register_parameter("adj_logits", None)
        self.register_buffer("adj", A, persistent=False)

        assert token_dim % gat_heads == 0
        d_head = token_dim // gat_heads
        self.gat1 = DenseGATLayer(token_dim, d_head=d_head, heads=gat_heads, concat=True, dropout=dropout)
        self.gat2 = DenseGATLayer(token_dim, d_head=token_dim, heads=1, concat=False, dropout=dropout)
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)

        self.pool = MaskedAttnPool(token_dim, hidden=max(32, token_dim//2), dropout=dropout)

        # Auxiliary temporal branch: final TCN / final Mamba1 / mid residual Mamba1
        if self.temp_branch == "tcn":
            self.shared_temp = TemporalConvNet(c2, blocks=tcn_blocks, kernel_size=tcn_kernel, dropout=tcn_dropout)
            self.fuse_proj = nn.Linear(token_dim + 2 * c2, token_dim)
        elif self.temp_branch == "mamba1":
            self.shared_temp = SharedMamba1Branch(
                c_in=c2, temp_dim=temp_dim, d_state=mamba1_d_state, d_conv=mamba1_d_conv,
                expand=mamba1_expand, proj_dropout=mamba1_proj_dropout,
                use_fast_path=bool(mamba1_use_fast_path),
            )
            self.fuse_proj = nn.Linear(token_dim + 2 * c2, token_dim)
        elif self.temp_branch == "mamba1_mid":
            self.shared_mid_temp = SharedMamba1Branch(
                c_in=c2, temp_dim=mid_temp_dim, d_state=mid_mamba1_d_state, d_conv=mid_mamba1_d_conv,
                expand=mid_mamba1_expand, proj_dropout=mid_mamba1_proj_dropout,
                use_fast_path=bool(mid_mamba1_use_fast_path),
            )
            self.mid_temp_proj = nn.Sequential(
                nn.Linear(c2, token_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            )
        else:
            raise ValueError(f"Unknown temp_branch: {self.temp_branch}")

        # Classifier heads:
        self.head_mode = str(head_mode)
        self.cls = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(token_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 1),
        )
        self.cos_fc = nn.Linear(token_dim, 1, bias=False)
        self.cos_scale = float(cos_scale)
        self.post_ln = nn.LayerNorm(token_dim)
        self.proj = nn.Sequential(nn.Linear(token_dim, token_dim), nn.ReLU(inplace=True), nn.Linear(token_dim, token_dim))

    def forward(self, x: torch.Tensor, node_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x.squeeze(1)              # (B,22,H,W)
        if self.input_layout == "tf":
            x = x.transpose(-2, -1).contiguous()  # raw T,F -> model F,T
        f = self.stem(x)
        f = self.stage1(f)
        f_mid = self.stage2_0(f)
        f = self.stage2_1(f_mid)

        B, C, Freq, Time = f.shape
        c2 = C // self.pad_to
        f = f.view(B, self.pad_to, c2, Freq, Time)

        # Preserve temporal structure: average only over frequency, not time.
        tok_seq = f.mean(dim=3)                    # (B,22,c2,T)

        # Main graph branch
        tok_main = tok_seq.mean(dim=-1)           # (B,22,c2)
        h = self.token_fc(tok_main)               # (B,22,d)

        adj_use = self.adj
        if self.training and self.dropedge > 0:
            adj_use = apply_dropedge(self.adj, self.dropedge)

        # The support mask is independent of the learned continuous edge weights.
        # DropEdge never thresholds or symmetrizes the trainable matrix.
        log_adj = F.logsigmoid(self.adj_logits.float()) if self.adj_logits is not None else None
        h1 = F.elu(self.gat1(h, adj_use, node_mask=node_mask, log_adj=log_adj))
        h = self.norm1(h + h1)
        h2 = F.elu(self.gat2(h, adj_use, node_mask=node_mask, log_adj=log_adj))
        h = self.norm2(h + h2)
        g_main = self.pool(h, node_mask=node_mask)
        g_main = self.post_ln(g_main)

        if self.temp_branch in ("tcn", "mamba1"):
            # Final auxiliary temporal branch (late)
            x_t = tok_seq.contiguous().view(B * self.pad_to, c2, Time)
            x_t = self.shared_temp(x_t)
            x_mean = x_t.mean(dim=-1)
            x_max = x_t.max(dim=-1).values
            x_t = torch.cat([x_mean, x_max], dim=1)   # (B*22, 2*c2)
            x_t = x_t.view(B, self.pad_to, 2 * c2)

            if node_mask is not None:
                nm = node_mask.unsqueeze(-1).float()
                g_temp = (x_t * nm).sum(dim=1) / nm.sum(dim=1).clamp_min(1.0)
            else:
                g_temp = x_t.mean(dim=1)

            g_cat = torch.cat([g_main, g_temp], dim=-1)
            g = self.fuse_proj(g_cat)
            g = self.post_ln(g)
            self.last_aux_temporal_embedding = g_temp

        elif self.temp_branch == "mamba1_mid":
            # Mid residual Mamba1 branch at stage2_0 output
            Bm, Cm, Fm, Tm = f_mid.shape
            cmid = Cm // self.pad_to
            f_mid_r = f_mid.view(Bm, self.pad_to, cmid, Fm, Tm)
            x_mid = f_mid_r.mean(dim=3)                        # (B,22,c2,Tm)
            x_mid = x_mid.contiguous().view(Bm * self.pad_to, cmid, Tm)   # (B*22,c2,Tm)
            z_mid = self.shared_mid_temp(x_mid)               # (B*22,c2,Tm)
            z_mid = z_mid.mean(dim=-1).view(Bm, self.pad_to, cmid)         # (B,22,c2)
            if node_mask is not None:
                nm = node_mask.unsqueeze(-1).float()
                g_temp_mid = (z_mid * nm).sum(dim=1) / nm.sum(dim=1).clamp_min(1.0)
            else:
                g_temp_mid = z_mid.mean(dim=1)
            g = g_main + self.mid_alpha * self.mid_temp_proj(g_temp_mid)
            g = self.post_ln(g)
            self.last_aux_temporal_embedding = g_temp_mid

        else:
            raise ValueError(f"Unknown temp_branch: {self.temp_branch}")

        self.last_embedding = g
        self.last_main_embedding = g_main

        if self.head_mode == "cosine":
            x = F.normalize(g, dim=-1)
            w = F.normalize(self.cos_fc.weight, dim=-1)
            return (x @ w.t()).squeeze(-1) * self.cos_scale
        return self.cls(g).squeeze(-1)

class RGMNet(GroupResNetGAT):
    """Convenience constructor for the 15 s learned-graph configuration."""
    def __init__(self, input_layout="tf", norm="gn", gn_groups=8, **kwargs):
        if input_layout not in ("tf", "legacy") or norm not in ("gn", "bn"):
            raise ValueError("Invalid input layout or normalization")
        config = dict(adj_kind="learnable", temp_branch="mamba1_mid")
        config.update(kwargs)
        super().__init__(**config)
        self.input_layout = input_layout
        if norm == "gn":
            convert_bn_to_gn(self, gn_groups)
