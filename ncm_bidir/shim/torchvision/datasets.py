"""torchvision.datasets.MNIST replacement: reads root/MNIST/raw/{train,t10k}-{images-idx3,labels-idx1}-ubyte[.gz]
into .data (uint8, N x 28 x 28) and .targets (int64, N), exactly as torchvision does. No download."""
import gzip, os
import numpy as np
import torch


def _read(path):
    for p in (path, path + ".gz"):
        if os.path.exists(p):
            with (gzip.open(p, "rb") if p.endswith(".gz") else open(p, "rb")) as f:
                raw = f.read()
            magic = int.from_bytes(raw[0:4], "big")
            nd = magic % 256
            dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
            return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * nd).reshape(dims)
    raise FileNotFoundError(f"MNIST file not found: {path}[.gz] (copy data/MNIST/raw from the Mac)")


class MNIST:
    def __init__(self, root, train=True, download=False, **_):
        raw = os.path.join(root, "MNIST", "raw")
        pre = "train" if train else "t10k"
        self.data = torch.from_numpy(_read(os.path.join(raw, f"{pre}-images-idx3-ubyte")).copy())
        self.targets = torch.from_numpy(_read(os.path.join(raw, f"{pre}-labels-idx1-ubyte")).astype(np.int64))

    def __len__(self):
        return len(self.data)
