"""ANALYTICAL side of experiment 1: operation counts only, no timing. -> predictions.json
Per token and block, in multiply-adds (d = width, L = tokens, T = 512 text tokens, f = feed-forward width):
  self-attention scores and mixing 2Ld | its 4 projections 4d^2 | cross-attention 2d^2 + 2Td (text keys and values are reused) | feed-forward 2df | position, norm, scale and add steps: almost no arithmetic, counted in bytes moved"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); D, F, T, N = 1536, 8960, 512, 30
GRIDS = {3600: (5, 20, 36), 7800: (5, 30, 52), 14040: (9, 30, 52), 32760: (21, 30, 52)}


def macs(L):
    return dict(attention=2 * L * L * D, attn_proj=4 * L * D * D, cross=L * (2 * D * D + 2 * T * D), ffn=2 * L * D * F)


def shares(L):
    m = macs(L); s = sum(m.values()); return {k: v / s for k, v in m.items()}


def moved_bytes(L):
    """32-bit stream: about 15 elementwise passes for norms, scaling, residual adds, and about 24 for rotating queries and keys; each reads two arrays and writes one."""
    one = L * D * 4; return dict(norm_mod=15 * 3 * one, rope=24 * 3 * one)


def cap(share, speedup):
    return 1 / (1 - share + share / speedup)


if __name__ == "__main__":
    out = {}
    for L in GRIDS:
        s = shares(L); out[L] = dict(gmacs_per_forward=N * sum(macs(L).values()) / 1e9, shares=s, gbytes_moved_per_forward=N * sum(moved_bytes(L).values()) / 1e9, best_forward_speedup_if_attention_at_20pct_is_perfect=cap(s["attention"], 5), if_attention_free=cap(s["attention"], 1e9), if_ffn_free=cap(s["ffn"], 1e9))
        print(L, "tokens |", round(out[L]["gmacs_per_forward"]), "GMAC per forward |", {k: f"{100 * v:.0f}%" for k, v in s.items()}, "| 20% attention, ideal:", round(cap(s["attention"], 5), 2), "x | attention free:", round(cap(s["attention"], 1e9), 2), "x | moved", round(out[L]["gbytes_moved_per_forward"], 1), "GB")
    print("attention reaches half of the arithmetic at", round((4 * D * D + 2 * D * D + 2 * T * D + 2 * D * F) / (2 * D)), "tokens"); json.dump(out, open(os.path.join(H, "predictions.json"), "w"), indent=1)
