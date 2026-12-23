"""Minimal stand-in for torchvision: only datasets.MNIST(root, train, download=False) with .data and .targets."""
from . import datasets  # noqa: F401
