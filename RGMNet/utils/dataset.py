"""Lazy HDF5 reader for a single test split (X, y)."""
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class EEGDataset(Dataset):
    def __init__(self, path, pad_to=22):
        self.path = Path(path)
        self.pad_to = pad_to
        self._file = None
        with h5py.File(self.path, "r") as f:
            x, y = f["X"], f["y"]
            if x.ndim != 5 or x.shape[1] != 1 or x.shape[0] == 0:
                raise ValueError("Expected nonempty X with shape (N,1,C,T,F)")
            self.n, _, self.channels, self.steps, self.freq = x.shape
            if not 1 <= self.channels <= pad_to:
                raise ValueError("Unexpected number of EEG channels")
            self.y = np.asarray(y).reshape(-1)
            if len(self.y) != self.n or not np.isin(self.y, [0, 1]).all():
                raise ValueError("Expected one binary label per sample")
        self.node_mask = torch.arange(pad_to) < self.channels

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        x = np.zeros((1, self.pad_to, self.steps, self.freq), dtype=np.float32)
        x[:, :self.channels] = np.asarray(self._file["X"][index], dtype=np.float16)
        return torch.from_numpy(x), int(self.y[index])

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
