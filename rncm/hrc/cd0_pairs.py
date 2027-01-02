"""CD0 counterfactual context pairs (CONTEXT_DEPENDENT_EXPERIMENT_MATRIX.md §5.2). CPU, numpy, small (64 bases).

Per base context (state before frame 0, noise table U, two MNIST test glyphs), three variants:
  NUIS    same state and noise, both glyphs replaced by glyphs of other classes  -> identical dynamics
  SAME    one digit's initial position shifted (within +-4 px) and/or velocity changed (+-1 per axis); both digits'
          first-bounce times and the context's bounce counts unchanged           -> same stochastic structure
  STRUCT  a change from the SAME proposal that moves that digit's first bounce by >= 3 frames or into / out of the
          window; the other digit's first bounce and the context's bounce counts unchanged -> structure changed
first_bounce counts frames 4..14 as 0..10, 11 = no bounce (as EvalSet.graphs[c][d]["first_bounce"])."""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import simcoupled as SC  # noqa: E402

SEED = 85_300
N_BASE = 64
ID0 = 9_000_000                  # keyed-sampler ids of the pair contexts: ID0 + 4 * base + variant (0 base, 1 NUIS, 2 SAME, 3 STRUCT)
VARIANTS = ("BASE", "NUIS", "SAME", "STRUCT")


def first_bounce(state4):
    """state4 (n, 2, 4) before frame 4's wall check -> (n, 2) first wall-check index with a bounce in 0..10, else 11."""
    n = len(state4)
    out = np.full((n, 2), 11, int)
    sx, sy, dx, dy = [state4[..., j].astype(int).copy() for j in range(4)]
    for s in range(11):
        hit = (sx < 0) | (sx >= SC.LIM) | (sy < 0) | (sy >= SC.LIM)
        out = np.where((out == 11) & hit, s, out)
        sx += dx; sy += dy
    return out


def _ctx(st, U):
    r = SC.simulate(st, U, 4)
    return first_bounce(r["state"]), r["cnt"]


def build(seed=SEED, n_base=N_BASE, max_tries=2000):
    rng = np.random.default_rng(seed)
    bank, lab = SC.digits(False)
    held = SC.HELD
    out = dict(state=[], U=[], ids=[], base=[], variant=[], fb=[], digit=[])
    nb = 0
    while nb < n_base:
        st = SC.sample_state(rng, 1)
        U = rng.random((1, 2, SC.KMAX, 2))
        ids = SC.sample_ids(rng, 1, lab, "train")
        fb0, cnt0 = _ctx(st, U)
        same = struct = None
        for _ in range(max_tries):
            d = int(rng.integers(0, 2))
            dp = rng.integers(-4, 5, 2); dv = rng.integers(-1, 2, 2)
            if not (dp.any() or dv.any()):
                continue
            s2 = st.copy()
            s2[0, d, :2] += dp; s2[0, d, 2:] += dv
            if (s2[0, d, :2] < 0).any() or (s2[0, d, :2] >= SC.LIM).any() or (np.abs(s2[0, d, 2:]) > 4).any():
                continue
            fb, cnt = _ctx(s2, U)
            if (cnt != cnt0).any() or fb[0, 1 - d] != fb0[0, 1 - d]:
                continue
            if fb[0, d] == fb0[0, d]:
                same = same or (s2, d)
            elif abs(int(fb[0, d]) - int(fb0[0, d])) >= 3 or ((fb[0, d] == 11) != (fb0[0, d] == 11)):
                struct = struct or (s2, d)
            if same and struct:
                break
        if not (same and struct):
            continue                                                           # no valid pair: draw a new base
        while True:                                                            # NUIS: glyphs of other classes
            nid = SC.sample_ids(rng, 1, lab, "train")
            if (lab[nid[0]] != lab[ids[0]]).all() and not held[lab[nid[0, 0]], lab[nid[0, 1]]]:
                break
        for v, (s_v, ids_v, d_v) in enumerate(((st, ids, -1), (st, nid, -1), (same[0], ids, same[1]), (struct[0], ids, struct[1]))):
            out["state"].append(s_v[0]); out["U"].append(U[0]); out["ids"].append(ids_v[0])
            out["base"].append(nb); out["variant"].append(v); out["digit"].append(d_v)
            out["fb"].append(_ctx(s_v, U)[0][0])
        nb += 1
    o = {k: np.array(v) for k, v in out.items()}
    g = bank[o["ids"]].astype(np.float32) / 255.0
    full = SC.simulate(o["state"], o["U"], SC.T_ALL, g)
    o["frames"] = full["frames"].astype(np.float32)
    o["labels"] = lab[o["ids"]]
    o["key_ids"] = ID0 + 4 * o["base"] + o["variant"]
    return o


if __name__ == "__main__":
    o = build()
    print({k: v.shape for k, v in o.items()})
    fb = o["fb"].reshape(-1, 4, 2)
    print("fb changes (SAME, STRUCT):", (fb[:, 2] != fb[:, 0]).any(1).mean(), (fb[:, 3] != fb[:, 0]).any(1).mean())
