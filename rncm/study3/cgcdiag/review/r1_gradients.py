"""Review item 1: does the ACTUAL training signal raise or lower the probability of useful plans? (CPU only)

(b) Per-example gradients of the arm's own training losses, rebuilt from latent_gen.step_loss / catgen.step_loss_cat /
    selvq.step_loss_p4 with their mask distributions (prior rows: cosine-count hidden slots, visible slots = the posterior
    code, soft target q for C0/SGSS and hard argmin target for LAT40SG; posterior rows: r_masks realizer CE with the
    posterior plan). Losses enter the step as loss_r + loss_s (each a mean over its own rows), so the step direction is
    g_R + g_P. For each context:
      single reference  g(x_obs): the observed dev2 future, M_OBS mask draws;
      expected          E_k g(x_k): the 16 F2 valid futures of the context, M_FUT mask draws each.
    Effect on plan probabilities: the directional derivative of log Q(z_i | c, sigma) (sampler path, 1 keyed CPU order)
    and of log p0(z_i | c) along -g (one SGD step direction), by central finite differences in parameter space
    (step H along the unit direction, x ||g||). Parameters of the posterior encoder cannot change log Q (asserted), so
    only generator-side parameters are perturbed; the shared transformer, from_c and embeddings are included.
    The codebook is an EMA buffer, not a gradient parameter; its update is not part of g.
(a) Realized update: log Q and log p0 of the same plans under gen_120k.pt (step 3750) and gen.pt (step 7500): the
    actual optimizer trajectory (AdamW) over the second half of training.
Plans: the 16 part-G prior plans per context (gate.pt), labelled later by r_combine.py.
usage: python r1_gradients.py ARM [NCTX]
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rcommon as R  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

M_OBS, M_FUT, KP = 8, 2, 16
H = 1e-2
ORDER_SEED, MASK_SEED, POST_SEED = 72_001, 72_101, 72_201
SS, PS, LG, Mo = R.SS, R.PS, R.LG, R.Mo


def contexts(arm, n):
    z = np.load(os.path.join(R.C.RES3, "cgcdiag", "data_snapshot", f"{arm}_gate.npz"))
    return [int(i) for i in np.flatnonzero(z["valid"])[:n]]


def posterior(arm, gen, ctx, codes):
    """q (B, 20, V) and the arm's posterior code for the visible plan (sampled for soft arms, argmin for LAT40SG)."""
    with torch.no_grad():
        if R.EP.ARMS[arm]["kind"] == "cat":
            q = gen.post.q_of(ctx, codes).float()
            idx = q.argmax(-1)
        else:
            q, idx = R.SV.posterior_q(gen, ctx, codes)
            q = q.float()
    return q, idx


def losses(arm, gen, ctx, X, n_mask, g):
    """X (B, 340) futures of one context (ctx (1, ...)); -> (loss_P, loss_R) averaged as in training over n_mask draws."""
    B = X.shape[0]
    Xr = X.repeat_interleave(n_mask, 0)
    cr = ctx.expand(Xr.shape[0], *ctx.shape[1:])
    q, idx = posterior(arm, gen, cr, Xr)
    soft = arm.split("_")[0] != "LAT40SG"
    k = torch.multinomial(q.reshape(-1, R.V), 1, generator=g).view(-1, R.N_S) if soft else idx
    s_vec = gen.s_embed_ids(k)
    n = Xr.shape[0]
    # prior rows
    u = torch.rand(n, generator=g)
    ks = Mo.cosine_count(torch.tensor(float(R.N_S)), u)
    s_hid = torch.rand(n, R.N_S, generator=g).argsort(1).argsort(1) < ks[:, None]
    allm = torch.ones(n, R.NT, dtype=torch.bool)
    _, ls = gen.forward_s(cr, Xr, allm, s_vec, s_hid)
    lp = ls.float().log_softmax(-1)
    T = q if soft else F.one_hot(idx, R.V).float()
    loss_P = (-(T * lp).sum(-1))[s_hid].mean()
    # posterior rows
    torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g)))
    mask = LG.r_masks(n, R.CPU)
    lc, _ = gen.forward_s(cr, Mo.corrupt(Xr, mask), mask, s_vec, torch.zeros(n, R.N_S, dtype=torch.bool))
    loss_R = F.cross_entropy(lc[mask].float(), Xr[mask])
    return loss_P, loss_R


def grads(gen, params, loss):
    gs = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(params, gs)]


@torch.no_grad()
def logq(prior_fn, ctx, Z, ids):
    """path log Q (one keyed CPU order, passes 1/3/5/11) and log p0 (pass-1 logits, nothing visible)."""
    B = Z.shape[0]
    o = SS.KeyDraw(ids, ORDER_SEED, R.CPU).perm(R.N_S, a=7)
    s = torch.zeros(B, R.N_S, dtype=torch.long)
    hid = torch.ones(B, R.N_S, dtype=torch.bool)
    lq = torch.zeros(B, dtype=torch.float64)
    lp0 = None
    done = 0
    for j, c in enumerate(SS.S_COUNTS):
        pick = torch.zeros(B, R.N_S, dtype=torch.bool)
        pick.scatter_(1, o[:, done:done + c], True)
        l = prior_fn(ctx.expand(B, *ctx.shape[1:]), s, hid).float().log_softmax(-1).gather(-1, Z[..., None])[..., 0].double()
        if j == 0:
            lp0 = l.sum(1)
        lq += (l * pick).sum(1)
        s = torch.where(pick, Z, s)
        hid = hid & ~pick
        done += c
    return lq, lp0


@torch.no_grad()
def fd(prior_fn, params, d, ctx, Z, ids):
    """directional derivative of (log Q, log p0) along the unit vector of d (list of tensors) -> two (B,) arrays."""
    nrm = torch.sqrt(sum((x.double() ** 2).sum() for x in d)).item()
    if nrm == 0:
        return np.zeros(len(Z)), np.zeros(len(Z)), 0.0
    keep = [p.detach().clone() for p in params]
    for p, x in zip(params, d):
        p.add_(x, alpha=H / nrm)
    a = logq(prior_fn, ctx, Z, ids)
    for p, k, x in zip(params, keep, d):
        p.copy_(k).add_(x, alpha=-H / nrm)
    b = logq(prior_fn, ctx, Z, ids)
    for p, k in zip(params, keep):
        p.copy_(k)
    return ((a[0] - b[0]) / (2 * H)).numpy(), ((a[1] - b[1]) / (2 * H)).numpy(), nrm


def main(arm, nctx):
    t0 = time.time()
    tok, gen, prior_fn = R.load_cpu(arm)
    _, gen_mid, prior_mid = R.load_cpu(arm, "gen_120k.pt")
    params = [p for n, p in gen.named_parameters() if not n.startswith("post.")]
    post_params = [p for n, p in gen.named_parameters() if n.startswith("post.")]
    ev = R.C.dev2()
    gate = torch.load(os.path.join(R.RUNS, arm, "gate.pt"), weights_only=False)
    fut = torch.load(os.path.join(R.C.RUNS3, "f2", "futures", "futures_codes.pt"), weights_only=False)["codes"].long()
    out = {k: [] for k in ("ctx", "lq", "lp0", "lq_mid", "lp0_mid", "norms", "cos", "dlq", "dlp0")}
    g = torch.Generator().manual_seed(MASK_SEED)
    for n_done, i in enumerate(contexts(arm, nctx)):
        t = time.time()
        x_obs, ctx = R.encode_cpu(tok, ev.frames[i:i + 1])
        X = fut[i * 16:(i + 1) * 16]
        Z = gate["z"][i * KP:(i + 1) * KP].long()
        ids = torch.arange(i * KP, (i + 1) * KP)
        if n_done == 0:                                    # log Q depends on generator-side parameters only
            lqz = prior_fn(ctx.expand(2, *ctx.shape[1:]), Z[:2], torch.ones(2, R.N_S, dtype=torch.bool)).float().log_softmax(-1).sum()
            gp = torch.autograd.grad(lqz, post_params, allow_unused=True)
            assert all(x is None or x.abs().max() == 0 for x in gp), "posterior parameters affect log Q"
        dirs = {}
        for tag, XX, nm in (("obs", x_obs, M_OBS), ("exp", X, M_FUT)):
            lP, lR = losses(arm, gen, ctx, XX, nm, g)
            dirs[f"P_{tag}"] = grads(gen, params, lP)
            dirs[f"R_{tag}"] = grads(gen, params, lR)
        flat = {k: torch.cat([x.reshape(-1) for x in v]) for k, v in dirs.items()}
        cs = lambda a, b: float(F.cosine_similarity(flat[a], flat[b], dim=0))
        out["cos"].append([cs("P_obs", "P_exp"), cs("R_obs", "R_exp"), cs("P_obs", "R_obs"), cs("P_exp", "R_exp")])
        lq, lp0 = logq(prior_fn, ctx, Z, ids)
        lqm, lp0m = logq(prior_mid, ctx, Z, ids)
        out["lq"].append(lq.numpy()); out["lp0"].append(lp0.numpy()); out["lq_mid"].append(lqm.numpy()); out["lp0_mid"].append(lp0m.numpy())
        D_lq, D_lp0, N = [], [], []
        for k in ("P_obs", "R_obs", "P_exp", "R_exp"):
            neg = [-x for x in dirs[k]]                    # SGD step direction
            a, b, nrm = fd(prior_fn, params, neg, ctx, Z, ids)
            D_lq.append(a); D_lp0.append(b); N.append(nrm)
        out["dlq"].append(np.stack(D_lq)); out["dlp0"].append(np.stack(D_lp0)); out["norms"].append(N); out["ctx"].append(i)
        if n_done == 0:                                     # finite-difference linearity check (step 2H)
            global H
            H0 = H; H = 2 * H0
            a2, _, _ = fd(prior_fn, params, [-x for x in dirs["P_obs"]], ctx, Z, ids)
            H = H0
            out["fd_check"] = dict(H=D_lq[0].tolist(), H2=a2.tolist())
        print(arm, "ctx", i, f"{time.time() - t:.0f}s", "cos(P_obs,P_exp) %.3f cos(R_obs,R_exp) %.3f" % (out["cos"][-1][0], out["cos"][-1][1]), flush=True)
    R.check_no_gpu()
    np.savez_compressed(os.path.join(R.OUT, f"r1_{arm}.npz"), ctx=np.array(out["ctx"]), lq=np.stack(out["lq"]), lp0=np.stack(out["lp0"]),
                        lq_mid=np.stack(out["lq_mid"]), lp0_mid=np.stack(out["lp0_mid"]), norms=np.array(out["norms"]),
                        cos=np.array(out["cos"]), dlq=np.stack(out["dlq"]), dlp0=np.stack(out["dlp0"]),
                        dirs=np.array(["P_obs", "R_obs", "P_exp", "R_exp"]))
    json.dump(dict(arm=arm, nctx=len(out["ctx"]), sec=time.time() - t0, fd_check=out.get("fd_check"), H=H, M_OBS=M_OBS, M_FUT=M_FUT),
              open(os.path.join(R.OUT, f"r1_{arm}.json"), "w"), indent=1)
    print(arm, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24)
