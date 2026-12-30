"""Review item 3: representation equivalence from effects (CPU only; existing checkpoints; no training).

Part B (deterministic effects, no sampling noise): for each context and each of the 20 slots, the reference plan z_ref
(the observed future's posterior plan from gate.pt) has that slot replaced by
    NN    the nearest other code (cosine, plan codebook)        embedding similarity
    QA1/2 the two most probable OTHER codes under q(.|x_obs)    posterior-interchangeable codes
    RA/RB two uniform keyed random codes                        arbitrary codes
and the effect is the mean per-token KL( R(.|z_ref) || R(.|z') ) of the realizer's first-pass (all 340 tokens hidden)
predictive distribution. KL ~ 0 means the realizer ignores the change. Also whole-plan references: POST (an independent
posterior draw, soft arms), RAND20, SHUF and MASK.

Part A (matched trajectories): on N_A contexts, 4 keyed slots per context; substitutions by NN codes and by random codes:
every single (4), pair (6) and the joint 4-slot substitution, all realized under the same K_A realization keys as the
reference. Detected trajectories are identity-ordered with the evaluator's track_legal (anchored at the true frame-4
positions) and the SIGNED displacement vectors (variant - reference, same key; 10 frames x 2 objects x 2 coords) are
saved, so additivity can be tested on vectors before magnitudes.
usage: python r3_equivalence.py ARM [N_B] [N_A]
"""
import os, sys, time, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rcommon as R  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SS, PS, Mo = R.SS, R.PS, R.Mo
K_A, N_SLOT_A = int(os.environ.get("RNCM_KA", "4")), 4      # RNCM_KA > 4: higher-power part-A rerun (new file names)
SEED_RND, SEED_SLOT, SEED_REAL = 73_001, 73_101, 73_201
BS = 64


def contexts(arm, n):
    z = np.load(os.path.join(R.C.RES3, "cgcdiag", "data_snapshot", f"{arm}_gate.npz"))
    return [int(i) for i in np.flatnonzero(z["valid"])[:n]]


@torch.no_grad()
def first_pass_logp(gen, ctx, Z, s_hid=None):
    B = Z.shape[0]
    s_hid = torch.zeros(B, R.N_S, dtype=torch.bool) if s_hid is None else s_hid
    out = []
    for a in range(0, B, BS):
        b = min(B, a + BS)
        mask = torch.ones(b - a, R.NT, dtype=torch.bool)
        lc = SS._logits(gen, ctx[a:b], torch.zeros(b - a, R.NT, dtype=torch.long), mask, gen.s_embed_ids(Z[a:b]), s_hid[a:b])[0]
        out.append(lc.float().log_softmax(-1))
    return torch.cat(out)


def kl_rows(lp_ref, lp):
    """mean per-token KL(ref || var): lp_ref (340, V), lp (B, 340, V) -> (B,)"""
    p = lp_ref.exp()
    return (p[None] * (lp_ref[None] - lp)).sum(-1).mean(-1)


@torch.no_grad()
def realize_track(tok, gen, ctx, Z, ids, seed, ev, cidx):
    codes = torch.cat([PS.realize(gen, ctx[a:a + BS], ids[a:a + BS], seed, Z[a:a + BS]) for a in range(0, len(Z), BS)])
    fr = R.C.decode(tok, codes)
    det = R.detect_cpu(fr[:, None])                                   # (B, 1, 10, 2, 2)
    raw = R.EM.with_frame4(det, ev, cidx)                             # (B, 1, 11, 2, 2)
    start = ev.pos[cidx, 0]
    tpos = R.M.track_legal(raw.reshape(-1, 11, 2, 2), start, [ev.graphs[i] for i in cidx])
    ill, _ = R.M.illegal_videos(raw.numpy(), [ev.graphs[i] for i in cidx], R.EM.TOL_ILL, unordered=True, w=2)
    return tpos[:, 1:].numpy(), ill[:, 0]


@torch.no_grad()
def main(arm, n_b, n_a):
    t0 = time.time()
    tok, gen, _ = R.load_cpu(arm)
    ev = R.C.dev2()
    gate = torch.load(os.path.join(R.RUNS, arm, "gate.pt"), weights_only=False)
    cb = F.normalize(gen.post.vq.cb.float(), dim=-1)
    sim = cb @ cb.T
    sim.fill_diagonal_(-2)
    nn_code = sim.argmax(1)
    soft = arm.split("_")[0] != "LAT40SG"
    res = dict(B={}, A={})
    # ---------------- part B
    cl = contexts(arm, n_b) if n_b > 0 else []                                # n_b = 0: part A only (part B file untouched)
    KL = np.zeros((len(cl), R.N_S, 5)); EMB = np.zeros((len(cl), R.N_S, 5)); QP = np.zeros((len(cl), R.N_S, 5))
    WHOLE = {k: [] for k in ("POST", "RAND20", "SHUF", "MASK")}
    for n, i in enumerate(cl):
        x_obs, ctx = R.encode_cpu(tok, ev.frames[i:i + 1])
        zr = gate["z_ref"][i].long()
        if R.EP.ARMS[arm]["kind"] == "cat":
            q = gen.post.q_of(ctx, x_obs).float()[0]
        else:
            q = R.SV.posterior_q(gen, ctx, x_obs)[0].float()[0]
        ids = torch.tensor([i])
        rnd = torch.stack([SS.KeyDraw(ids, SEED_RND + a, R.CPU).nu()[0] for a in range(2)])     # (2, 20)
        qa = q.clone(); qa[torch.arange(R.N_S), zr] = -1
        qtop = qa.topk(2, -1).indices                                                         # (20, 2)
        subs = torch.stack([nn_code[zr], qtop[:, 0], qtop[:, 1], rnd[0], rnd[1]], 1)          # (20, 5)
        Z = zr[None, None].repeat(R.N_S, 5, 1)
        for j in range(R.N_S):
            Z[j, :, j] = subs[j]
        Z = Z.reshape(-1, R.N_S)
        cR = ctx.expand(Z.shape[0] + 1, *ctx.shape[1:])
        lp = first_pass_logp(gen, cR, torch.cat([zr[None], Z]))
        kl = kl_rows(lp[0], lp[1:]).view(R.N_S, 5)
        KL[n] = kl.numpy()
        EMB[n] = (1 - (cb[subs] * cb[zr][:, None]).sum(-1)).numpy()
        QP[n] = q.gather(-1, subs).numpy()
        # whole-plan references
        zp = SS.KeyDraw(ids, SEED_RND + 7, R.CPU).gumbel(q.log()[None], 900, 1)[0]
        zs = gate["z_ref"][cl[(n + 1) % len(cl)]].long()
        Zw = torch.stack([zp, rnd[0], zs, zr])
        sh = torch.zeros(4, R.N_S, dtype=torch.bool); sh[3] = True
        lpw = first_pass_logp(gen, ctx.expand(4, *ctx.shape[1:]), Zw, sh)
        klw = kl_rows(lp[0], lpw).numpy()
        for k, v in zip(("POST", "RAND20", "SHUF", "MASK"), klw):
            WHOLE[k].append(float(v))
        print(arm, "B ctx", i, f"{time.time() - t0:.0f}s", flush=True)
    if n_b > 0:
      np.savez_compressed(os.path.join(R.OUT, f"r3B_{arm}.npz"), ctx=np.array(cl), kl=KL, emb=EMB, qprob=QP,
                        subs_kind=np.array(["NN", "QA1", "QA2", "RA", "RB"]), **{f"whole_{k}": np.array(v) for k, v in WHOLE.items()})
    # ---------------- part A
    ca = contexts(arm, n_a)
    var_names = ["REF"]
    sets = [c for r in (1, 2, 4) for c in itertools.combinations(range(N_SLOT_A), r)]
    for kind in ("NN", "RAND"):
        var_names += [f"{kind}{''.join(map(str, s))}" for s in sets]
    TP = np.zeros((len(ca), len(var_names), K_A, 10, 2, 2), np.float32)
    ILL = np.zeros((len(ca), len(var_names), K_A), bool)
    SLOTS = np.zeros((len(ca), N_SLOT_A), int)
    for n, i in enumerate(ca):
        _, ctx = R.encode_cpu(tok, ev.frames[i:i + 1])
        zr = gate["z_ref"][i].long()
        ids = torch.tensor([i])
        slots = SS.KeyDraw(ids, SEED_SLOT, R.CPU).perm(R.N_S, a=1)[0, :N_SLOT_A]
        SLOTS[n] = slots.numpy()
        rc = SS.KeyDraw(ids, SEED_RND + 11, R.CPU).nu()[0]
        Zs = [zr]
        for kind in ("NN", "RAND"):
            for s in sets:
                z = zr.clone()
                for t in s:
                    j = slots[t]
                    z[j] = nn_code[zr[j]] if kind == "NN" else rc[j]
                Zs.append(z)
        Zs = torch.stack(Zs)                                                   # (nvar, 20)
        nv = len(Zs)
        for e in range(K_A):
            cR = ctx.expand(nv, *ctx.shape[1:])
            rid = torch.full((nv,), i)                                         # same key for every variant
            tp, ill = realize_track(tok, gen, cR, Zs, rid, SEED_REAL + e, ev, [i] * nv)
            TP[n, :, e], ILL[n, :, e] = tp, ill
        print(arm, "A ctx", i, f"{time.time() - t0:.0f}s", flush=True)
    R.check_no_gpu()
    sfx = "" if K_A == 4 else f"_K{K_A}"
    np.savez_compressed(os.path.join(R.OUT, f"r3A_{arm}{sfx}.npz"), ctx=np.array(ca), tpos=TP, ill=ILL, slots=SLOTS, variants=np.array(var_names),
                        true_pos=ev.pos[ca][:, 1:].numpy())
    json.dump(dict(arm=arm, n_b=len(cl), n_a=len(ca), K_A=K_A, sec=time.time() - t0), open(os.path.join(R.OUT, f"r3_{arm}{sfx}.json"), "w"), indent=1)
    print(arm, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32, int(sys.argv[3]) if len(sys.argv) > 3 else 12)
