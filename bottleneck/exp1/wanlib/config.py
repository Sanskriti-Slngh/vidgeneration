"""Wan 2.1 T2V 1.3B settings (values from mlx-video config.py, MIT)."""
from dataclasses import dataclass
@dataclass
class WanModelConfig:
    num_layers: int = 30
    patch_size: tuple = (1, 2, 2); text_len: int = 512; in_dim: int = 16; dim: int = 1536; ffn_dim: int = 8960; freq_dim: int = 256; text_dim: int = 4096; out_dim: int = 16; num_heads: int = 12
    window_size: tuple = (-1, -1); qk_norm: bool = True; cross_attn_norm: bool = True; eps: float = 1e-6
