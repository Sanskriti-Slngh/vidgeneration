"""Audit item 4 (CPU only): does the identity metric notice two digits exchanging trajectories? And does a proposed swap detector?

Videos (first n test contexts, the recorded future): 'true' as simulated; 'swapped': from future frame SWAP_AT on, each glyph is drawn on the
other digit's path (paths, shapes and the set of digits unchanged). 'one glyph duplicated' and 'wrong digits' bracket the scale.
identity      : probe.identity (unordered digit-pair classifier), as used by the evaluation.
swap detector : positions of each TRUE glyph by template fit (probe.fit_positions), compared with the two trajectories found by the locator
                and tracked from the known start (as in the evaluation). A frame is 'swapped' when glyph 0 sits on trajectory 1 and glyph 1
                on trajectory 0 (sum of distances smaller that way); only frames with the two trajectories >= MIN_SEP px apart are scored.
-> results/audit_identity_swap.json
"""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

import paths
from util import dump
from sim import simulate
from probe import render, load_probe, identity, locate, track, fit_positions

N, SWAP_AT, MIN_SEP = 48, 3, 8.0


def draw(glyphs, pos):
    """glyphs (n, 2, 32, 32), pos (n, T, 2, 2) -> (n, T, 64, 64)."""
    return torch.stack([render(glyphs, pos[:, t, None].long())[:, 0] for t in range(pos.shape[1])], 1)


@torch.no_grad()
def main():
    s = simulate(4321, 2048, False)
    pos = torch.from_numpy(s["pos"][:N, 5:]).long()                     # n, 10, 2, 2
    g = torch.from_numpy(s["glyphs"][:N])
    labels = torch.from_numpy(s["labels"][:N])
    net, loc = load_probe()
    true = draw(g, pos)
    swapped = true.clone()
    swapped[:, SWAP_AT:] = draw(g.flip(1), pos[:, SWAP_AT:])           # glyph d drawn on path 1-d
    dup = draw(torch.stack([g[:, 0], g[:, 0]], 1), pos)                  # both paths carry glyph 0
    wrong = draw(g.roll(1, 0), pos)
    res = {}
    for name, v in (("true", true), ("swapped", swapped), ("one glyph duplicated", dup), ("wrong digits", wrong)):
        flat = v.reshape(-1, 64, 64)
        ident = identity(net, flat, labels[:, None].expand(-1, 10, -1).reshape(-1, 2)).view(N, 10)
        traj = track(locate(loc, flat).view(N, 10, 2, 2), pos[:, 0].float())          # n, 10, path, (x, y)
        fit, _ = fit_positions(flat, g[:, None].expand(-1, 10, -1, -1, -1).reshape(-1, 2, 32, 32))
        fit = fit.view(N, 10, 2, 2).float()                                            # n, 10, glyph, (x, y)
        same = (fit[:, :, 0] - traj[:, :, 0]).norm(dim=-1) + (fit[:, :, 1] - traj[:, :, 1]).norm(dim=-1)
        cross = (fit[:, :, 0] - traj[:, :, 1]).norm(dim=-1) + (fit[:, :, 1] - traj[:, :, 0]).norm(dim=-1)
        scored = (traj[:, :, 0] - traj[:, :, 1]).norm(dim=-1) >= MIN_SEP
        sw = (cross < same) & scored
        after = torch.zeros(10, dtype=torch.bool); after[SWAP_AT:] = True
        res[name] = dict(identity=round(ident.mean().item(), 4),
                         swap_rate_frames_before=round((sw[:, ~after].sum() / scored[:, ~after].sum()).item(), 4),
                         swap_rate_frames_after=round((sw[:, after].sum() / scored[:, after].sum()).item(), 4),
                         share_frames_scored=round(scored.float().mean().item(), 3))
        print(name, res[name], flush=True)
    res["settings"] = dict(n=N, swap_at_future_frame=SWAP_AT, min_sep_px=MIN_SEP, device="cpu")
    dump(res, "audit_identity_swap.json")


if __name__ == "__main__":
    main()
