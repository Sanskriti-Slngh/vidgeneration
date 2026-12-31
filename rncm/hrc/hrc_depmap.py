"""Dependency map of the existing HRC generator (CPU; EXPLORATORY; evidence for PROPOSAL_HRC_SELECTIVE.md §1).

Question: is the weak coupling measured so far (PROTOCOL_HRC.md §12.11, §13.6) uniformly weak, or already SELECTIVE
(a few strong, context-dependent edges among many null ones)?

Measure (intervention sensitivity, not mutual information): for a source slot s and a target slot t, on the model's own
PRIOR plan zb (fwd2, contexts 0..N-1), with video hidden,
    D[s, t] = KL( p(z_t | c, O) || p(z_t | c, O with z_s set to its alternative code) )        (nats)
where O is the visible set of the block and the alternative code of s is the most probable code other than zb_s under
p_fac (coarse: z1 hidden, z2 hidden; fine: z1 visible, z2 hidden), as B-opp's edits. Blocks:
  D11   coarse -> coarse    target z1_t hidden; other z1 visible; z2 hidden                      (8 x 8)
  D12   coarse -> fine      all z2 hidden (the generation-time dependence of fine on coarse)     (8 x 16)
  D12L  coarse -> fine      only z2_t hidden (given every other fine slot)                        (8 x 16)
  D22   fine -> fine        z1 visible; only z2_t hidden                                          (16 x 16)
  D21   fine -> coarse      only z1_t hidden; z2 visible. UNTRAINED role (V, share 0): reported, not interpreted
  DV    slot -> video       full plan visible, video hidden: mean over the 340 tokens of KL of p(v_k | c, plan)  (24)
Statistics per block: mean D; the share of the context-mean matrix's mass in its top 10% of edges (uniform = 0.10);
the mean per-context top-10% share; the share of contexts whose strongest edge is the block's globally strongest edge;
the median coefficient of variation of D over contexts for the 10% strongest edges (context dependence).
-> results/hrc/depmap/depmap_<arm>.json
usage: venv python rncm/hrc/hrc_depmap.py --arm HRCe2_s40 [--n 128]"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import models as Mo  # noqa: E402
import hrc_model as HM, hrc_sample as HS  # noqa: E402
C = H.C


def kl(lp, lq):
    """KL(p || q) over the last axis from log-probabilities."""
    return (lp.exp() * (lp - lq)).sum(-1)


class Probe:
    def __init__(self, m, x):
        self.m, self.x = m, x
        B = x.shape[0]
        self.v = torch.zeros(B, Mo.N_TOK, dtype=torch.long)
        self.vm = torch.ones(B, Mo.N_TOK, dtype=torch.bool)

    @torch.no_grad()
    def lp(self, z1, z2, h1, h2, video=False):
        lv, l1, l2 = HS.logits(self.m, self.x, self.v, self.vm, z1, h1, z2, h2)
        if video:
            return F.log_softmax(lv.float(), -1)
        return F.log_softmax(l1.float(), -1), F.log_softmax(l2.float(), -1)


def stats(D, name):
    """D (n, S, T) per-context sensitivities (nan on the diagonal of square blocks)."""
    Dm = np.nanmean(D, 0)
    flat = Dm[~np.isnan(Dm)].ravel()
    k = max(1, int(round(0.1 * flat.size)))
    top = np.sort(flat)[::-1]
    per = []
    for d in D:
        f = d[~np.isnan(d)].ravel()
        per.append(np.sort(f)[::-1][:k].sum() / max(f.sum(), 1e-12))
    flatD = D.reshape(D.shape[0], -1)
    valid = ~np.isnan(flatD[0])
    gi = np.nanargmax(np.where(np.isnan(Dm), -1, Dm).ravel())
    arg = np.array([np.nanargmax(np.where(np.isnan(r), -1, r)) for r in flatD])
    thr = top[k - 1]
    strong = (Dm.ravel() >= thr) & valid
    cv = flatD[:, strong].std(0) / (flatD[:, strong].mean(0) + 1e-12)
    return dict(block=name, shape=list(Dm.shape), mean=float(np.nanmean(D)), max_edge_mean=float(top[0]),
                top10_share_of_mean_matrix=float(top[:k].sum() / max(flat.sum(), 1e-12)),
                top10_share_per_context_mean=float(np.mean(per)),
                share_contexts_top_edge_is_global_top=float((arg == gi).mean()),
                median_cv_strong_edges=float(np.median(cv)), matrix_mean=np.round(Dm, 4).tolist())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("RNCM_THREADS", "4")))
    t0 = time.time()
    n = a.n
    m = HM.HRCGen()
    m.load_state_dict(torch.load(os.path.join(H.RUNS, f"gen_{a.arm}", "gen.pt"), map_location="cpu"))
    m.eval()
    ev = C.dev2()
    tok = C.load_tok("A_ovr", dev="cpu")
    _, ctx = C.encode(tok, ev.frames[:n], bs=64, dev="cpu")
    f2 = torch.load(os.path.join(H.RUNS, "eval", a.arm, "fwd2.pt"), weights_only=False)
    z1, z2 = f2["z1"][:n].long(), f2["z2"][:n].long()
    P = Probe(m, ctx)
    K1, K2 = HM.K1, HM.K2
    T1, F1 = torch.ones(n, K1, dtype=torch.bool), torch.zeros(n, K1, dtype=torch.bool)
    T2, F2 = torch.ones(n, K2, dtype=torch.bool), torch.zeros(n, K2, dtype=torch.bool)
    lp1f, _ = P.lp(z1, z2, T1, T2)
    _, lp2f = P.lp(z1, z2, F1, T2)

    def alt(lp, z):
        q = lp.clone(); q.scatter_(2, z[..., None], float("-inf")); return q.argmax(-1)
    a1, a2 = alt(lp1f, z1), alt(lp2f, z2)

    def edit(z, s, al):
        z = z.clone(); z[:, s] = al[:, s]; return z
    out = {}
    D = np.full((n, K1, K1), np.nan)                                       # coarse -> coarse
    for t in range(K1):
        h1 = F1.clone(); h1[:, t] = True
        b, _ = P.lp(z1, z2, h1, T2)
        for s in range(K1):
            if s != t:
                e, _ = P.lp(edit(z1, s, a1), z2, h1, T2)
                D[:, s, t] = kl(b[:, t], e[:, t]).numpy()
    out["D11"] = stats(D, "coarse->coarse")
    print("D11", round(time.time() - t0), flush=True)
    D = np.zeros((n, K1, K2))                                              # coarse -> fine, z2 all hidden
    _, b = P.lp(z1, z2, F1, T2)
    for s in range(K1):
        _, e = P.lp(edit(z1, s, a1), z2, F1, T2)
        D[:, s] = kl(b, e).numpy()
    out["D12"] = stats(D, "coarse->fine (fine undecided)")
    print("D12", round(time.time() - t0), flush=True)
    D = np.zeros((n, K1, K2)); D22 = np.full((n, K2, K2), np.nan)
    for t in range(K2):                                                    # only z2_t hidden
        h2 = F2.clone(); h2[:, t] = True
        _, b = P.lp(z1, z2, F1, h2)
        for s in range(K1):
            _, e = P.lp(edit(z1, s, a1), z2, F1, h2)
            D[:, s, t] = kl(b[:, t], e[:, t]).numpy()
        for s in range(K2):
            if s != t:
                _, e = P.lp(z1, edit(z2, s, a2), F1, h2)
                D22[:, s, t] = kl(b[:, t], e[:, t]).numpy()
        print("t", t, round(time.time() - t0), flush=True)
    out["D12L"] = stats(D, "coarse->fine (given all other fine)")
    out["D22"] = stats(D22, "fine->fine (given all other fine and coarse)")
    D = np.zeros((n, K2, K1))                                              # fine -> coarse (untrained role)
    for t in range(K1):
        h1 = F1.clone(); h1[:, t] = True
        b, _ = P.lp(z1, z2, h1, F2)
        for s in range(K2):
            e, _ = P.lp(z1, edit(z2, s, a2), h1, F2)
            D[:, s, t] = kl(b[:, t], e[:, t]).numpy()
    out["D21"] = stats(D, "fine->coarse (UNTRAINED role V)")
    print("D21", round(time.time() - t0), flush=True)
    bv = P.lp(z1, z2, F1, F2, video=True)
    DV = np.zeros((n, K1 + K2))
    for s in range(K1 + K2):
        zz1, zz2 = (edit(z1, s, a1), z2) if s < K1 else (z1, edit(z2, s - K1, a2))
        DV[:, s] = kl(bv, P.lp(zz1, zz2, F1, F2, video=True)).mean(-1).numpy()
    out["DV"] = dict(block="slot->video (mean KL per video token)", per_slot_mean=np.round(DV.mean(0), 5).tolist(),
                     coarse_mean=float(DV[:, :K1].mean()), fine_mean=float(DV[:, K1:].mean()),
                     top3_share=float(np.sort(DV.mean(0))[::-1][:3].sum() / DV.mean(0).sum()),
                     median_cv_over_contexts=float(np.median(DV.std(0) / (DV.mean(0) + 1e-12))))
    assert not torch.cuda.is_initialized()
    res = dict(label="EXPLORATORY CPU dependency map (PROPOSAL_HRC_SELECTIVE.md §1); intervention sensitivity, not MI",
               arm=a.arm, n=n, seconds=round(time.time() - t0), blocks=out)
    os.makedirs(os.path.join(H.RES, "depmap"), exist_ok=True)
    json.dump(res, open(os.path.join(H.RES, "depmap", f"depmap_{a.arm}.json"), "w", newline="\n"), indent=1)
    print("wrote", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
