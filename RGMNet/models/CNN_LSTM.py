"""CNN+LSTM: reconstructed reference architecture from the parameter-counting script.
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


class PlainBlock(nn.Module):
    def __init__(self, ci, co, groups, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, stride=(1, stride), padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(co), nn.ReLU(),
            nn.Conv2d(co, co, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(co), nn.ReLU())

    def forward(self, x):
        return self.net(x)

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
            return PlainBlock(ci, co, c, stride)
        self.blocks = nn.Sequential(block(c*w,c*w,1), block(c*w,c*w,1),
                                    block(c*w,c*c2,2), block(c*c2,c*c2,1))

    def forward(self, x):
        return self.blocks(self.stem(x.squeeze(1).transpose(-1,-2).contiguous()))


class CNNLSTM(nn.Module):
    def __init__(self, c=22, w=8, c2=16, dropout=0.5, lstm_hidden=64,
                 lstm_layers=1, reduction=16, norm="gn", gn_groups=8):
        super().__init__()
        dim = c*c2
        self.backbone = ReferenceBackbone(c, w, c2)
        self.attention = nn.Identity()
        self.lstm = nn.LSTM(dim, lstm_hidden, num_layers=lstm_layers, batch_first=True)
        dim = lstm_hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        if norm == "gn":
            convert_bn_to_gn(self, gn_groups)
        elif norm != "bn":
            raise ValueError("Invalid normalization")

    def forward(self, x):
        x = self.attention(self.backbone(x))
        x = x.mean(dim=2).transpose(1,2).contiguous()
        _, (h, _) = self.lstm(x)
        x = h[-1]
        return self.head(x).squeeze(-1)
