"""Model constructors; inputs are (B, 1, C, T, F) in the default layout."""
from .RGMNet import RGMNet
from .CNN import CNN
from .ResNet import ResNet
from .RDA import RDA
from .CNN_LSTM import CNNLSTM
from .GAT_TCN import GATTCN
from .Gatformer import Gatformer

MODELS = {"rgmnet": RGMNet, "cnn": CNN, "resnet": ResNet, "rda": RDA,
          "cnn_lstm": CNNLSTM, "gat_tcn": GATTCN, "gatformer": Gatformer}
MASKED_MODELS = {"rgmnet", "gat_tcn", "gatformer"}
PAPER_MODELS = {"gat_tcn", "gatformer"}


def build_model(name, steps=29, freq=114, **kwargs):
    if name in PAPER_MODELS:
        kwargs = {"steps": steps, "freq": freq, **kwargs}
    return MODELS[name](**kwargs)
