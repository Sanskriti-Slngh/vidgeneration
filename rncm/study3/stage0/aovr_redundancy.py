"""Stage 0-CPU task 1 (approved 2026-12-29): effect-redundancy of the A_ovr tokens. Do many token sequences decode to the
same video? CPU only (GPU visible, never initialized; asserted). dev2 contexts 0..N-1 (true futures), frozen A_ovr.

Per context, from the true future's codes x (levels G0..G3 = 4 / 16 / 64 / 256 tokens; A_ovr levels each quantize the
same latent on their own grid and the decoder fuses them, i.e. levels are NOT residual):
  single substitutions  4 keyed positions per level x {NN: nearest other code of that level's codebook, RAND: keyed}
  whole-level           every token of level g -> its NN code / a keyed random code
  coarse-only decodes   levels > g replaced by the learned [DROP] maps (g = 0, 1, 2): what each prefix carries
Measures vs the unsubstituted decode (REF): tracked-trajectory displacement (px per position), legality bottleneck and
LEGAL, VREF (nearest of the 64 evaluator refs), frame MAE; re-encoding encode(decode(x')) of single substitutions:
does the substituted position snap back to the original code, keep the substitute, or move elsewhere; how many other
positions change.
usage: python aovr_redundancy.py [N=128]
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "cgcdiag", "review"))
import rcommon as R  # noqa: E402  (CPU helpers: threads, BELOW_NORMAL priority, CPU locator)
import numpy as np  # noqa: E402
import torch  # noqa: E402

C, M, EM, Mo, SS = R.C, R.M, R.EM, R.Mo, R.SS
OUT = os.path.join(C.RES3, "stage0")
GROUPS, OFFS = Mo.GROUPS, Mo.OFFS
SEED_POS, SEED_RND = 75_001, 75_002
N_POS = 4


@torch.no_grad()
def decode(tok, codes, upto=3, bs=64):
    out = []
    for i in range(0, len(codes), bs):
        out.append(tok.decode(Mo.split_codes(codes[i:i + bs]), upto=upto).float().clamp(0, 1))
    return torch.cat(out)


@torch.no_grad()
def encode_frames(tok, fr, bs=64):
    return torch.cat([torch.cat(tok.encode(fr[i:i + bs]), 1) for i in range(0, len(fr), bs)])


def evaluate(det, ev, c, ref_tp=None):
    """det (k, 10, 2, 2) raw detections for context c -> tracked (k, 11, 2, 2), worst (k,), vref (k,)."""
    k = len(det)
    raw = EM.with_frame4(torch.as_tensor(det)[None].float(), ev, [c])[0]
    tp = M.track_legal(raw, ev.pos[[c] * k, 0], [ev.graphs[c]] * k).numpy().astype(np.float64)
    ill, worst = M.illegal_videos(raw[None].numpy(), [ev.graphs[c]], EM.TOL_ILL, unordered=True, w=2)
    refs = ev.refs[c].numpy().astype(np.float64)
    vref = np.sqrt(((tp[:, None] - refs[None]) ** 2).sum(-1).mean((-1, -2))).min(1)
    return tp, worst[0], vref


def main(n):
    t0 = time.time()
    tok = C.load_tok("A_ovr", dev="cpu")
    vq = tok.tok.vq
    cbs = [vq.cb(k).float() for k in range(4)]
    nn_of = []
    for k in range(4):
        cb = torch.nn.functional.normalize(cbs[k], dim=-1)
        sim = cb @ cb.T; sim.fill_diagonal_(-2)
        nn_of.append(sim.argmax(1))
    ev = C.dev2()
    rows = []
    for c in range(n):
        x = encode_frames(tok, ev.frames[c:c + 1, 5:].float())[0]                   # (340,)
        ids = torch.tensor([c])
        variants, names, meta = [x], ["REF"], [None]
        for g in range(4):
            pos = SS.KeyDraw(ids, SEED_POS + g, R.CPU).perm(GROUPS[g])[0, :N_POS] + OFFS[g]
            rnd = SS.KeyDraw(ids, SEED_RND + g, R.CPU).perm(Mo.VOCAB)[0]
            for j, p in enumerate(pos.tolist()):
                for kind in ("NN", "RAND"):
                    v = x.clone()
                    v[p] = nn_of[g][x[p]] if kind == "NN" else (rnd[j] if rnd[j] != x[p] else rnd[j + N_POS])
                    variants.append(v); names.append(f"single_{kind}_G{g}"); meta.append((p, int(x[p]), int(v[p])))
            for kind in ("NN", "RAND"):
                v = x.clone(); sl = slice(OFFS[g], OFFS[g + 1])
                v[sl] = nn_of[g][x[sl]] if kind == "NN" else rnd[:GROUPS[g]] if GROUPS[g] <= Mo.VOCAB else rnd[:GROUPS[g]]
                variants.append(v); names.append(f"level_{kind}_G{g}"); meta.append(None)
        V = torch.stack(variants)
        fr = decode(tok, V)
        frc = [decode(tok, x[None], upto=g) for g in range(3)]                       # coarse-only decodes
        fr_all = torch.cat([fr] + frc)
        names_all = names + [f"upto_G{g}" for g in range(3)]
        det = R.detect_cpu(fr_all[None])[0].numpy()                                 # (k, 10, 2, 2)
        tp, worst, vref = evaluate(det, ev, c)
        disp = np.sqrt(((tp[:, 1:] - tp[:1, 1:]) ** 2).sum(-1)).mean((-1, -2))       # px per tracked position vs REF
        mae = (fr_all - fr_all[:1]).abs().mean((1, 2, 3)).numpy()
        # re-encoding of single substitutions
        sing = [i for i, nm in enumerate(names) if nm.startswith("single_")]
        re = encode_frames(tok, fr[sing])
        x_re = encode_frames(tok, fr[:1])[0]
        for r_i, i in enumerate(sing):
            p, orig, subst = meta[i]
            rows.append(dict(ctx=c, name=names[i], disp=float(disp[i]), mae=float(mae[i]), legal=bool(worst[i] <= EM.TOL_ILL),
                             legal_ref=bool(worst[0] <= EM.TOL_ILL), dworst=float(worst[i] - worst[0]),
                             vref_ok=bool(vref[i] <= EM.TOL_ILL), vref_ok_ref=bool(vref[0] <= EM.TOL_ILL), dvref=float(vref[i] - vref[0]),
                             snap_back=bool(re[r_i, p] == orig), keeps_subst=bool(re[r_i, p] == subst),
                             others_changed=int(((re[r_i] != x_re) & (torch.arange(340) != p)).sum()),
                             ref_reencode_exact=bool((x_re == x).all())))
        for i, nm in enumerate(names_all):
            if nm.startswith("level_") or nm.startswith("upto_"):
                rows.append(dict(ctx=c, name=nm, disp=float(disp[i]), mae=float(mae[i]), legal=bool(worst[i] <= EM.TOL_ILL),
                                 legal_ref=bool(worst[0] <= EM.TOL_ILL), dworst=float(worst[i] - worst[0]),
                                 vref_ok=bool(vref[i] <= EM.TOL_ILL), vref_ok_ref=bool(vref[0] <= EM.TOL_ILL), dvref=float(vref[i] - vref[0])))
        if c % 16 == 0:
            print(f"ctx {c} {time.time() - t0:.0f}s", flush=True)
    R.check_no_gpu()
    # summaries
    summ = {}
    for nm in sorted(set(r["name"] for r in rows)):
        rr = [r for r in rows if r["name"] == nm]
        d = np.array([r["disp"] for r in rr])
        s = dict(n=len(rr), disp_median_px=float(np.median(d)), disp_mean_px=float(d.mean()),
                 share_disp_lt_0p5px=float((d < 0.5).mean()), share_disp_gt_2px=float((d > 2).mean()),
                 mae_mean=float(np.mean([r["mae"] for r in rr])),
                 legal_rate=float(np.mean([r["legal"] for r in rr])), legal_rate_ref=float(np.mean([r["legal_ref"] for r in rr])),
                 legal_flips=float(np.mean([r["legal"] != r["legal_ref"] for r in rr])),
                 vref_rate=float(np.mean([r["vref_ok"] for r in rr])), vref_rate_ref=float(np.mean([r["vref_ok_ref"] for r in rr])),
                 dworst_mean=float(np.mean([r["dworst"] for r in rr])), dvref_mean=float(np.mean([r["dvref"] for r in rr])))
        if nm.startswith("single_"):
            s.update(snap_back=float(np.mean([r["snap_back"] for r in rr])), keeps_subst=float(np.mean([r["keeps_subst"] for r in rr])),
                     others_changed_mean=float(np.mean([r["others_changed"] for r in rr])),
                     ref_reencode_exact=float(np.mean([r["ref_reencode_exact"] for r in rr])))
        summ[nm] = s
    json.dump(dict(n_ctx=n, seeds=dict(pos=SEED_POS, rnd=SEED_RND), summary=summ, sec=time.time() - t0),
              open(os.path.join(OUT, "aovr_redundancy.json"), "w"), indent=1)
    np.save(os.path.join(OUT, "aovr_redundancy_rows.npy"), np.array(rows, dtype=object), allow_pickle=True)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 128)
