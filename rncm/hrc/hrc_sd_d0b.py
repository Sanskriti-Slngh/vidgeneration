"""D0b: stricter structural controls for the D0 result (EXPLORATORY pilot for the Approach D preregistration; CPU only;
no training; reads S1 / D0 outputs and never writes them).

D0 (PROTOCOL_HRC.md §15.4) compared the measured top-k graph with UNIFORM random graphs of the same size. The measured
graphs are dominated by within-level edges (s41: 108 of 110 at rho 0.20), so D0 cannot separate "which specific pairs"
from "which level blocks" or "which slots have many edges". D0b adds, at rho = 0.20 only:
  block_r   random graphs with exactly the measured graph's edge count in each of the 4 level blocks
            (z1->z1, z1->z2, z2->z1, z2->z2), uniform within a block (no self-loops)
  degree_r  directed double-edge-swap rewirings of the measured graph (every in- and out-degree preserved exactly;
            no self-loops or duplicates), 20 * k accepted swaps
  measured  the D0 measured_0.20 graph (recomputed from struct.npz and checked equal to D0's stored graph)
r = 0..2, keyed seeds 65_000 + 1000 * seed_index + 100 * kind + r. Evaluation: dev2 256..511 (inside D0's held-out
range, disjoint from discovery 0..255; enforced), S1's RM-CE estimator and masks exactly (hrc_sd_precheck.rmce).
-> prints JSON; per-context values saved next to the script output (scratch), never in runs/hrc/sd_s1."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run from the main checkout (reads runs/hrc/sd_s1)
import hrc_common as H
H.set_threads()
import numpy as np
import torch
C = H.C
import hrc_sd as SD
import hrc_sd_eval as SE
import hrc_sd_precheck as P

RHO, N_R, SEED0 = 0.20, 3, 65_000
BLOCKS = ((0, 8, 0, 8), (0, 8, 8, 24), (8, 24, 0, 8), (8, 24, 8, 24))   # (src lo, hi, dst lo, hi); g[i, j] = edge i -> j


def block_random(G, seed):
    g = torch.Generator().manual_seed(int(seed))
    out = torch.zeros_like(G)
    for (a, b, c, d) in BLOCKS:
        cells = [(i, j) for i in range(a, b) for j in range(c, d) if i != j]
        n = int(G[a:b, c:d].sum())
        for t in torch.randperm(len(cells), generator=g)[:n].tolist():
            out[cells[t]] = 1.0
    return out


def degree_rewire(G, seed, mult=20):
    rng = np.random.default_rng(int(seed))
    A = G.numpy().astype(bool).copy()
    edges = [tuple(e) for e in np.argwhere(A)]
    k, acc, tries = len(edges), 0, 0
    while acc < mult * k and tries < 200 * mult * k:
        tries += 1
        e1, e2 = rng.choice(k, 2, replace=False)
        (a, b), (c, d) = edges[e1], edges[e2]
        if len({a, b, c, d}) < 4 or A[a, d] or A[c, b]:
            continue
        A[a, b] = A[c, d] = False; A[a, d] = A[c, b] = True
        edges[e1], edges[e2] = (a, d), (c, b); acc += 1
    return torch.as_tensor(A.astype(np.float32)), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=256)
    ap.add_argument("--n", type=int, default=256)
    a = ap.parse_args()
    assert not torch.cuda.is_initialized()
    root, models = os.path.join(H.RUNS, "sd_s1"), H.RUNS
    arm = f"SDd_s{a.seed}"
    S = np.load(os.path.join(root, arm, "struct.npz"))
    I, n_disc = S["I"], int(S["n"])
    ids = list(range(a.start, a.start + a.n))
    if set(range(n_disc)) & set(ids):
        raise ValueError("evaluation overlaps discovery")
    Gm = P.measured_graph(I, RHO)
    D = np.load(os.path.join(root, arm, "precheck_D0.npz"))
    names = list(D["graph_names"])
    assert np.array_equal(D["graphs"][names.index("measured_0.20")], Gm.numpy()), "measured graph differs from D0's"
    si = P.SEEDS.index(a.seed)
    gs = dict(measured=Gm, dense=torch.ones(SD.S, SD.S) * SD.OFFDIAG, empty=torch.zeros(SD.S, SD.S))
    for r in range(N_R):
        gs[f"uniform_{r}"] = torch.as_tensor(D["graphs"][names.index(f"random_0.20_{r}")])
        gs[f"block_{r}"] = block_random(Gm, SEED0 + 1000 * si + 100 * 1 + r)
        gs[f"degree_{r}"], acc = degree_rewire(Gm, SEED0 + 1000 * si + 100 * 2 + r)
        assert acc >= 10 * int(Gm.sum()), acc
    for nm, G in gs.items():
        if nm.startswith(("block", "degree")):
            assert int(G.sum()) == int(Gm.sum()) and not G.diagonal().any()
        if nm.startswith("block"):
            assert all(int(G[a_:b, c:d].sum()) == int(Gm[a_:b, c:d].sum()) for a_, b, c, d in BLOCKS)
        if nm.startswith("degree"):
            assert torch.equal(G.sum(0), Gm.sum(0)) and torch.equal(G.sum(1), Gm.sum(1))
    tok = C.load_tok("A_ovr", dev="cpu")
    ev = C.dev2()
    codes, ctx = C.encode(tok, ev.frames[a.start:a.start + a.n], bs=64, dev="cpu")
    m = SE.load_sd(os.path.join(models, f"gen_{arm}", "gen.pt"), torch.device("cpu"))
    masks = P.pm_masks_for(ids)
    res = {k: [] for k in gs}
    t0 = time.time()
    for i in range(0, a.n, 64):
        j = min(a.n, i + 64)
        zs = torch.as_tensor(SE.zstar_only(m, ctx[i:j], codes[i:j]).astype(np.int64))
        for nm, G in gs.items():
            res[nm].append(P.rmce(m, ctx[i:j], zs, masks[i:j], G))
        print("D0b", arm, j, "/", a.n, round(time.time() - t0), "s", file=sys.stderr, flush=True)
    res = {k: np.concatenate(v) for k, v in res.items()}
    np.savez(a.out + ".npz", ids=np.array(ids), graphs=np.stack([gs[k].numpy() for k in gs]), graph_names=np.array(list(gs)),
             **{f"rmce_{k}": v for k, v in res.items()})
    span = res["empty"].mean() - res["dense"].mean()
    out = dict(label="EXPLORATORY D0b pilot (Approach D design); CPU; no training", seed=a.seed, n=a.n, start=a.start,
               rmce={k: float(v.mean()) for k, v in res.items()}, span=float(span))
    rng = np.random.default_rng(0)
    for kind in ("uniform", "block", "degree"):
        ctrl = np.mean([res[f"{kind}_{r}"] for r in range(N_R)], 0)
        d = ctrl - res["measured"]
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        out[f"delta_{kind}_minus_measured"] = dict(est=float(d.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
        out[f"retention_{kind}"] = float((res["empty"].mean() - ctrl.mean()) / span)
    out["retention_measured"] = float((res["empty"].mean() - res["measured"].mean()) / span)
    assert not torch.cuda.is_initialized()
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
