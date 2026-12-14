"""RDA: reconstructed reference architecture from the parameter-counting script.
Not verified against the historical experimental baseline.
"""
import torch
from torch import nn
from torch.nn import functional as F

def convert_bn_to_gn(module: torch.nn.Module, gn_groups: int = 8) -> torch.nn.Module:
    """Recursively replace BatchNorm layers with GroupNorm for better domain robustness."""
    for name, child in list(module.named_children()):
        convert_bn_to_gn(child, gn_groups=gn_groups)
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            c = int(child.num_features)
            g = int(min(max(1, gn_groups), c))
            setattr(module, name, nn.GroupNorm(g, c, affine=True))
    return module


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

class ReferenceBackbone(nn.Module):
    """Same grouped widths, spatial strides and block count as RGMNet.
    CNN removes shortcut connections; Res uses original GroupBasicBlock.
    Raw input is (B,1,C,T,F); transpose to (B,C,F,T), like --input_layout tf.
    """
    def __init__(self, c=22, w=8, c2=16):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(c, c*w, 3, stride=(1,2), padding=1,
                                          groups=c, bias=False), nn.BatchNorm2d(c*w), nn.ReLU())
        def block(ci, co, stride):
            return GroupBasicBlock(ci, co, groups=c, stride_t=stride)
        self.blocks = nn.Sequential(block(c*w,c*w,1), block(c*w,c*w,1),
                                    block(c*w,c*c2,2), block(c*c2,c*c2,1))

    def forward(self, x):
        return self.blocks(self.stem(x.squeeze(1).transpose(-1,-2).contiguous()))

class DualAttention(nn.Module):
    """Reference channel + spatial attention, CBAM-style, not original RDA code."""
    def __init__(self, c, reduction=16):
        super().__init__()
        h = max(1, c // reduction)
        self.channel = nn.Sequential(nn.Conv2d(c,h,1,bias=False), nn.ReLU(),
                                     nn.Conv2d(h,c,1,bias=False))
        self.spatial = nn.Conv2d(2,1,7,padding=3,bias=False)

    def forward(self, x):
        a = self.channel(x.mean((2,3),keepdim=True))
        b = self.channel(x.amax((2,3),keepdim=True))
        x = x * torch.sigmoid(a+b)
        return x * torch.sigmoid(self.spatial(torch.cat([x.mean(1,keepdim=True),
                                                        x.amax(1,keepdim=True)],1)))


class RDA(nn.Module):
    def __init__(self, c=22, w=8, c2=16, dropout=0.5, lstm_hidden=64,
                 lstm_layers=1, reduction=16, norm="gn", gn_groups=8):
        super().__init__()
        dim = c*c2
        self.backbone = ReferenceBackbone(c, w, c2)
        self.attention = DualAttention(dim, reduction)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        if norm == "gn":
            convert_bn_to_gn(self, gn_groups)
        elif norm != "bn":
            raise ValueError("Invalid normalization")

    def forward(self, x):
        x = self.attention(self.backbone(x))
        x = x.mean((2,3))
        return self.head(x).squeeze(-1)
