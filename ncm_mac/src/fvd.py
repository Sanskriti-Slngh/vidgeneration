"""Frechet Video Distance with the Kinetics-400 I3D (piergiaj/pytorch-i3d port of the DeepMind model).

As in Unterthiner et al. 2018: frames resized to 224x224 (bilinear), scaled to [-1, 1], features are
the 400-d logits (averaged over the remaining time axis). Grayscale is repeated to RGB.
Numbers are comparable across our own runs; cross-paper FVD values depend on implementation details.
"""
import os
import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F

from pytorch_i3d import InceptionI3d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Converted once from external/pytorch-i3d/models/rgb_imagenet.pt (legacy pickle) with a restricted
# unpickler that only allows tensor-rebuild globals; see README.
WEIGHTS = os.path.join(ROOT, "assets", "i3d_rgb_imagenet_k400.pt")


class I3DFeatures:
    def __init__(self, device):
        self.net = InceptionI3d(400, in_channels=3)
        self.net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        self.net.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, videos: torch.Tensor, bs: int = 16) -> np.ndarray:
        """videos: (N, T, H, W) in [0, 1] -> (N, 400) float64."""
        out = []
        for i in range(0, len(videos), bs):
            v = videos[i:i + bs].to(self.device).float()  # bs=8 keeps the I3D peak ~1-2 GB
            N, T, H, W = v.shape
            v = F.interpolate(v.reshape(N * T, 1, H, W), size=(224, 224), mode="bilinear", align_corners=False)
            v = (v * 2 - 1).clamp(-1, 1).reshape(N, T, 1, 224, 224).expand(N, T, 3, 224, 224)
            logits = self.net(v.permute(0, 2, 1, 3, 4).contiguous())  # N, 400, T'
            out.append(logits.mean(-1).float().cpu().double())
        return torch.cat(out).numpy()


def frechet(f1: np.ndarray, f2: np.ndarray) -> float:
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = scipy.linalg.sqrtm(s1 @ s2)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))
