"""STFT-adapted architecture reimplementation of Ji et al. (2024), doi:10.1142/S0129065724500412.
Pearson graph is computed from STFT features, not raw EEG.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class PaperGAT(nn.Module):
    """Multi-head additive attention, head averaging as in both papers."""
    def __init__(self, din, dout, heads, dropout):
        super().__init__()
        self.W = nn.Parameter(torch.empty(heads, din, dout))
        self.a_src = nn.Parameter(torch.empty(heads, dout))
        self.a_dst = nn.Parameter(torch.empty(heads, dout))
        for w in self.W:
            nn.init.xavier_uniform_(w)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj, valid):
        # x [B,T,C,D], adj [B,T,C,C] or [B,1,C,C]
        h = torch.einsum('btci,hio->bthco', x, self.W)
        src = torch.einsum('bthco,ho->bthc', h, self.a_src)
        dst = torch.einsum('bthco,ho->bthc', h, self.a_dst)
        e = F.leaky_relu(src.unsqueeze(-1)+dst.unsqueeze(-2), .2).float()
        mask = adj.unsqueeze(2)
        alpha = e.masked_fill(~mask, torch.finfo(e.dtype).min).softmax(-1)
        alpha = self.drop(alpha.masked_fill(~mask, 0)).to(h.dtype)
        out = torch.einsum('bthij,bthjo->bthio', alpha, h).mean(2)
        return out * valid[:,None,:,None].to(out.dtype)


def stft_graph(x, valid, threshold, scope):
    # Pearson of available STFT features, NOT raw EEG correlation or PLV.
    # Frame scope approximates Wang's time-dependent graph; window scope for Ji.
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        z = x.float()
        if scope == 'window':
            z = z.permute(0,2,1,3).flatten(2).unsqueeze(1)
        z = F.normalize(z-z.mean(-1,keepdim=True), dim=-1, eps=1e-8)
        adj = (z @ z.transpose(-1,-2)) >= threshold
        eye = torch.eye(z.size(-2),device=z.device,dtype=torch.bool)
        pair = valid[:,None,:,None] & valid[:,None,None,:]
        return (adj | eye) & pair


class CausalTCNBlock(nn.Module):
    def __init__(self, din, dout, dilation, kernel, dropout):
        super().__init__()
        self.pad = dilation*(kernel-1)
        self.c1 = nn.utils.weight_norm(nn.Conv1d(din,dout,kernel,dilation=dilation))
        self.c2 = nn.utils.weight_norm(nn.Conv1d(dout,dout,kernel,dilation=dilation))
        self.skip = nn.Conv1d(din,dout,1) if din != dout else nn.Identity()
        self.drop = nn.Dropout(dropout)
    def forward(self,x):
        y = self.drop(F.relu(self.c1(F.pad(x,(self.pad,0)))))
        y = self.drop(F.relu(self.c2(F.pad(y,(self.pad,0)))))
        return F.relu(y+self.skip(x))


class PaperBase(nn.Module):
    def __init__(self, layout, threshold, scope):
        super().__init__()
        self.layout, self.threshold, self.scope = layout, threshold, scope
    def prepare(self,x,node_mask):
        x=x.squeeze(1)
        # tf = stored [B,C,T,F]; legacy = stored [B,C,F,T].
        if self.layout == 'legacy':
            x=x.transpose(-1,-2)
        x=x.permute(0,2,1,3).contiguous()
        valid = (node_mask>0) if node_mask is not None else torch.ones(x.shape[0],x.shape[2],device=x.device,dtype=torch.bool)
        return x,valid,stft_graph(x,valid,self.threshold,self.scope)


class JiGATTCN(PaperBase):
    def __init__(self, freq, steps, layout, threshold, scope, dropout, out_dim=64):
        super().__init__(layout,threshold,scope)
        # Paper gives GAT inputs 512 and 128; second output not specified.
        self.adapter=nn.Linear(freq,512)
        self.gat1=PaperGAT(512,128,4,dropout)
        self.gat2=PaperGAT(128,out_dim,4,dropout)
        # Keep all channel features and apply causal TCN along actual STFT time.
        widths=[22*out_dim,16,8,4,1]
        self.tcn=nn.Sequential(*[CausalTCNBlock(a,b,2**i,3,dropout) for i,(a,b) in enumerate(zip(widths,widths[1:]))])
        self.cls=nn.Linear(steps,1)
    def forward(self,x,node_mask=None):
        x,valid,adj=self.prepare(x,node_mask)
        h=F.elu(self.gat1(self.adapter(x),adj,valid))
        h=F.elu(self.gat2(h,adj,valid))
        h=self.tcn(h.flatten(2).transpose(1,2).contiguous())
        return self.cls(h.squeeze(1)).squeeze(-1)


class GATTCN(JiGATTCN):
    def __init__(self, freq=114, steps=29, layout="tf", threshold=0.6,
                 scope="window", dropout=0.5, out_dim=64):
        super().__init__(freq, steps, layout, threshold, scope, dropout, out_dim)
