"""STFT-adapted architecture reimplementation of Wang et al. (2023), doi:10.1007/s13755-023-00239-6.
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


class WangGatformer(PaperBase):
    def __init__(self,freq,steps,layout,threshold,scope,dropout):
        super().__init__(layout,threshold,scope)
        self.gat1=PaperGAT(freq,64,2,dropout)
        self.gat2=PaperGAT(64,64,2,dropout)
        pe=torch.zeros(steps,128)
        pos=torch.arange(steps).float().unsqueeze(1)
        div=torch.exp(torch.arange(0,128,2).float()*(-math.log(10000)/128))
        pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        self.register_buffer('pe',pe.unsqueeze(0))
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=128,nhead=4,dim_feedforward=512,dropout=dropout,activation='relu',batch_first=True),num_layers=4)
        self.norm=nn.LayerNorm(128)
        self.cls=nn.Linear(128,1)
    def forward(self,x,node_mask=None):
        x,valid,adj=self.prepare(x,node_mask)
        h1=F.relu(self.gat1(x,adj,valid))
        h2=F.relu(self.gat2(h1,adj,valid)+h1)
        h=torch.cat([h1,h2],dim=-1)
        h=h.sum(2)/valid.sum(1).clamp_min(1)[:,None,None]
        h=self.encoder(h+self.pe[:,:h.shape[1]].to(h.dtype))
        return self.cls(self.norm(h.mean(1))).squeeze(-1)


class Gatformer(WangGatformer):
    def __init__(self, freq=114, steps=29, layout="tf", threshold=0.6,
                 scope="frame", dropout=0.5):
        super().__init__(freq, steps, layout, threshold, scope, dropout)
