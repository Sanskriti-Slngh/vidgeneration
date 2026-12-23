"""DIAGNOSTIC (exploratory, after the G3 failure and diag_explore): is the revision's weakness a REPRESENTATION problem
(the fine levels' information does not reach / cannot be read by the coarse revision tokens) or a LEARNING problem
(the information is there, the trained weights do not use it, e.g. because of the loss weighting or interference with the forward loss)?
No training, no parameter updates, no redesign. G3 verdict (FAIL) stands. Existing checkpoints only:
  A2   = runs/ft_rev/gen.pt          (revision-trained; Exp 1, 2, 3)
  init = ncm_mac/runs/gen_ncm_10k    (A2's starting point; Exp 3 only, gradients at the start of fine-tuning; also the frozen
                                      teacher that drafts on-policy examples, exactly as in training)
Data: held-out validation videos = data.eval_set('val', 384) (MNIST test digits, never seen in training), regenerated with
simdata.make_batch_state(rng 1234) so the simulator states exist (asserted identical). Exp 1/2 use videos 0..255, Exp 3 videos 256..383.
Revision covers levels 0..M=4 only, so "finer contributions" below means levels 3 and 4; levels 5..7 never reach the revision pass.

Exp 1  Oracle fine-level information (A2, full revision, training/teacher-forced path with the context prefix).
       Recorded future -> true codes c0..c4. Levels 0..2: each code replaced with prob rho by a uniformly random DIFFERENT code
       (rho in {0 = uncorrupted control, 0.5, 1.0}; the same corrupted codes in every condition, fixed generator seed).
       Levels 3..4 (the only thing that varies):
         correct   true c3, c4 (the residual of the TRUE coarse codes: oracle fine information)
         shuffled  c3, c4 of another validation video (roll by one)  -> in-distribution but wrong
         zeroed    zero contributions                               -> no fine information (never seen in training)
         blind     blind revision of the same coarse codes (levels 0..2 cannot see levels 3..4 by construction; checked here:
                   blind logits with correct vs shuffled fine must be identical)
       Per level 0..2: argmax accuracy against the true code on corrupted positions (recovery) and on clean positions (retention),
       mean probability of the true code, and paired repair counts on corrupted positions:
         repaired_by_fine  = correct-fine right AND alternative wrong;  harmed_by_fine = correct-fine wrong AND alternative right
       for alternative in {shuffled, zeroed, blind}. Paired bootstrap 95% CIs over videos (2000 resamples) for recovery differences.
Exp 2  Feedback sensitivity on natural drafts (A2 weights draft levels 0..4 at T=1, then the inference path with the cached prefix).
       Context and coarse draft (levels 0..2) fixed; only levels 3..4 replaced:
         own (reference), shuffled (another video's draft fine), zeroed, hardened (own fine as hard argmax codes instead of soft
         expected vectors), recorded (true c3, c4 of the recorded future), target (c3, c4 of the target future below);
       plus two scale references: blind (no fine at all, block-causal) and coarse_shuffled (levels 0..2 of another video, own fine).
       Per level 0..2 vs own: mean KL(own || cond) per position, total variation, share of argmax codes that change.
       Usefulness: target = the codes of the candidate (recorded + 15 re-simulated valid futures) nearest to the draft's LEVEL 0..2
       reconstruction (fine-independent, unlike training's level 0..4 choice, so no condition is favoured by the target);
       accuracy and probability of the target code per condition, paired bootstrap of (cond - own).
       Soft vs hard: for levels 3..4 of the drafts, entropy and max probability of the code distributions, ||soft - hard|| / ||hard||
       at full resolution and after pooling to grids 0..2.
       Path check: own-condition logits from the cached-prefix path equal the training path (max abs diff reported, must be < 1e-3).
Exp 3  Training interference (init and A2; 8 held-out batches of 16 with training's exact composition and corruption:
       8 forward-loss videos, 3+3 full revision (on-policy teacher drafts with nearest-of-16 targets + corrupted), 1+1 blind).
       torch.autograd.grad only (no optimizer, no .step, parameter checksum asserted unchanged).
       Shared parameters = those receiving gradient from both the forward loss F and the revision loss.
       Gradient norms (raw and with training's weights 8/16, 6/16, 2/16), cosines cos(F, R) for R in {full, blind, full on-policy,
       full corrupted, full levels 0..2 part, full levels 3..4 part, total revision}, cos(full 0..2 part, full 3..4 part),
       per parameter group, and a noise baseline: cos between the same loss on two different batches.
Documentation (computed, no GPU-dependent judgement): revision loss weights per level and their share of the whole objective;
       summed-latent pooling: per-token energy of each level's contribution after area pooling to grids 0..2, the fine/coarse ratio
       at the coarse tokens, and the size of the corruption signal at those tokens.
Budget: 5 minutes of wall clock for the whole process (ledger entries 'diag_repr*'); internal deadline 0.4 min early, hard kill outside:
usage: timeout -s KILL 300 python diag_repr.py
       complete run -> results/diag_repr.json (refuses to overwrite); stopped / failed / killed run -> results/diag_repr_partial_<start>.json
       (status incomplete_time | incomplete_error with traceback | 'running' if killed), never diag_repr.json.
CPU unit test of the gradient bookkeeping: python test_diag_repr_cpu.py
"""
import json, os, sys, time, traceback

T_START = time.time()
import numpy as np
import torch
import torch.nn.functional as F

import paths
from util import dump, ledger, setup_gpu
from train_gen import load_tok, encode_batch
from revise import M, RANDOM, load_rev
from data import eval_set, load_digits
from simdata import make_batch_state, candidate_videos
from train_bidir import CFG, START, TOK, onpolicy, corrupt_contribs

A2P = os.path.join(paths.HERE, "runs", "ft_rev", "gen.pt")
HARD_MIN = 5.0
N_VAL, N12, BS = 384, 256, 64
COARSE, FINE = (0, 1, 2), (3, 4)
OUT = os.path.join(paths.RESULTS, "diag_repr.json")
PARTIAL = os.path.join(paths.RESULTS, time.strftime("diag_repr_partial_%Y%m%d_%H%M%S.json", time.localtime(T_START)))


def spent_min():
    p = os.path.join(paths.RESULTS, "gpu_ledger.json")
    rows = json.load(open(p)) if os.path.exists(p) else []
    return sum(r["gpu_sec"] for r in rows if r["name"].startswith("diag_repr")) / 60


class Deadline:
    def __init__(self, minutes):
        self.t = time.time() + minutes * 60

    def check(self, where):
        if time.time() > self.t:
            raise TimeoutError(f"GPU limit reached at {where}")


def boot_ci(d, B=2000, seed=0):
    """Mean and percentile 95% CI of per-video values d (NaN = video without positions, dropped)."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return None
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return [round(float(d.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4), int(len(d))]


def per_video(val, mask):
    """(N, L) values, (N, L) bool -> per-video mean over masked positions (NaN where none)."""
    s, c = (val * mask).sum(1), mask.sum(1)
    return torch.where(c > 0, s / c.clamp(min=1), torch.full_like(s, float("nan"))).cpu().numpy()


def embed(tok, k, codes):
    return tok.vq.embed_level(k, codes)


# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def exp1(model, tok, z_ctx, codes, dev, dl):
    N = z_ctx.shape[0]
    V = tok.vq.vocab
    shuf = [c.roll(1, 0) for c in codes]
    res, checks = {}, {}
    for rho in (0.0, 0.5, 1.0):
        g = torch.Generator(device=dev).manual_seed(1000 + int(rho * 100))
        cor, mask = [], []
        for k in COARSE:
            m = torch.rand(codes[k].shape, device=dev, generator=g) < rho
            r = (codes[k] + torch.randint(1, V[k], codes[k].shape, device=dev, generator=g)) % V[k]
            cor.append(torch.where(m, r, codes[k]))
            mask.append(m)
        out = {}
        blind_diff = 0.0
        for cond in ("correct", "shuffled", "zeroed", "blind"):
            right = [torch.zeros_like(codes[k], dtype=torch.bool) for k in COARSE]
            ptrue = [torch.zeros(codes[k].shape, device=dev) for k in COARSE]
            for i in range(0, N, BS):
                sl = slice(i, i + BS)
                coarse = [embed(tok, k, cor[k][sl]) for k in COARSE]
                if cond == "zeroed":
                    fine = [torch.zeros_like(embed(tok, k, codes[k][sl])) for k in FINE]
                elif cond == "shuffled":
                    fine = [embed(tok, k, shuf[k][sl]) for k in FINE]
                else:
                    fine = [embed(tok, k, codes[k][sl]) for k in FINE]
                mode = "blind" if cond == "blind" else "full"
                lg = model.rev_logits(tok, coarse + fine, mode, z_ctx=z_ctx[sl])
                if cond == "blind":  # isolation check: blind levels 0..2 must ignore levels 3..4
                    lg2 = model.rev_logits(tok, coarse + [embed(tok, k, shuf[k][sl]) for k in FINE], "blind", z_ctx=z_ctx[sl])
                    blind_diff = max(blind_diff, max((lg[k] - lg2[k]).abs().max().item() for k in COARSE))
                for k in COARSE:
                    right[k][sl] = lg[k].argmax(-1) == codes[k][sl]
                    ptrue[k][sl] = lg[k].softmax(-1).gather(-1, codes[k][sl][..., None])[..., 0]
            out[cond] = dict(right=right, ptrue=ptrue)
            dl.check(f"exp1 rho={rho} {cond}")
        checks[f"blind_isolation_maxdiff_rho{rho}"] = blind_diff
        lev = {}
        for k in COARSE:
            m = mask[k]
            row = {}
            for cond, o in out.items():
                r, p = o["right"][k], o["ptrue"][k]
                row[cond] = dict(
                    recovery=round(r[m].float().mean().item(), 4) if m.any() else None,
                    retention=round(r[~m].float().mean().item(), 4) if (~m).any() else None,
                    p_true_corrupted=round(p[m].mean().item(), 4) if m.any() else None,
                    p_true_clean=round(p[~m].mean().item(), 4) if (~m).any() else None)
            if m.any():
                rc = out["correct"]["right"][k]
                for alt in ("shuffled", "zeroed", "blind"):
                    ra = out[alt]["right"][k]
                    n = m.sum().item()
                    row[f"correct_vs_{alt}"] = dict(
                        repaired_by_fine=round((rc & ~ra & m).sum().item() / n, 4),
                        harmed_by_fine=round((~rc & ra & m).sum().item() / n, 4),
                        recovery_diff_ci=boot_ci(per_video(rc.float(), m) - per_video(ra.float(), m)),
                        p_true_diff_ci=boot_ci(per_video(out["correct"]["ptrue"][k], m) - per_video(out[alt]["ptrue"][k], m)))
            if (~m).any():  # does wrong / missing fine information damage correct coarse codes?
                rc = out["correct"]["right"][k]
                row["retention_correct_minus"] = {alt: boot_ci(per_video(rc.float(), ~m) - per_video(out[alt]["right"][k].float(), ~m))
                                                  for alt in ("shuffled", "zeroed", "blind")}
            row["share_corrupted"] = round(m.float().mean().item(), 4)
            lev[f"L{k}"] = row
        res[f"rho{rho}"] = lev
    return res, checks


# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def fine_logits(model, tok, k, zhat_prev, pkv):
    h, _ = model.tf(model.level_inputs(tok, k, zhat_prev, zhat_prev.shape[0]), past=pkv)
    return model.heads[k](h).float()


@torch.no_grad()
def exp2(model, tok, x, b4, gl, z_ctx, codes, dev, dl):
    N = z_ctx.shape[0]
    conds = ("own", "shuffled", "zeroed", "hardened", "recorded", "target", "blind", "coarse_shuffled")
    kl = {c: [[] for _ in COARSE] for c in conds}
    tv = {c: [[] for _ in COARSE] for c in conds}
    chg = {c: [[] for _ in COARSE] for c in conds}
    acc = {c: [[] for _ in COARSE] for c in conds}
    pt = {c: [[] for _ in COARSE] for c in conds}
    draft_acc = [[] for _ in COARSE]
    target_is_recorded = []
    draft_l012_l34 = []
    softhard = {k: dict(entropy=[], maxp=[], rel_full=[], rel_grid=[[] for _ in COARSE]) for k in FINE}
    path_diff = None
    for ci, i in enumerate(range(0, N, BS)):
        sl = slice(i, i + BS)
        n = min(BS, N - i)
        torch.manual_seed(555_000 + ci)
        contribs, dcodes, _, pkv = model.draft2(tok, z_ctx[sl], 1.0)
        # target: candidate nearest to the draft's level 0..2 reconstruction (fine-independent)
        cands = candidate_videos(x[sl].cpu(), b4[i:i + n], torch.from_numpy(gl[i:i + n]), CFG["m_cand"], 4242 + ci, dev)
        flat = cands.reshape(-1, *cands.shape[2:])
        cc = [torch.cat(c) for c in zip(*[tok.encode_codes(flat[j:j + 64]) for j in range(0, len(flat), 64)])][:M + 1]
        m_ = cands.shape[1]
        zc = tok.vq.cumulative(cc[:3])[-1].view(n, m_, *contribs[0].shape[1:])
        jj = (zc - sum(contribs[:3]).float()[:, None]).pow(2).flatten(2).mean(-1).argmin(1)
        ar = torch.arange(n, device=dev)
        tgt = [c.view(n, m_, -1)[ar, jj] for c in cc]
        target_is_recorded += (jj == 0).tolist()
        own_fine = contribs[3:5]
        variants = dict(
            own=(contribs[:3] + own_fine, "full"),
            shuffled=(contribs[:3] + [c.roll(1, 0) for c in own_fine], "full"),
            zeroed=(contribs[:3] + [torch.zeros_like(c) for c in own_fine], "full"),
            hardened=(contribs[:3] + [embed(tok, k, dcodes[k]) for k in FINE], "full"),
            recorded=(contribs[:3] + [embed(tok, k, codes[k][sl]) for k in FINE], "full"),
            target=(contribs[:3] + [embed(tok, k, tgt[k]) for k in FINE], "full"),
            blind=(contribs, "blind"),
            coarse_shuffled=([c.roll(1, 0) for c in contribs[:3]] + own_fine, "full"))
        lg = {c: model.rev_logits(tok, v, mode, pkv=pkv) for c, (v, mode) in variants.items()}
        if ci == 0:
            lg_tr = model.rev_logits(tok, variants["own"][0], "full", z_ctx=z_ctx[sl])
            path_diff = max((lg["own"][k] - lg_tr[k]).abs().max().item() for k in range(M + 1))
        for k in COARSE:
            lp0 = lg["own"][k].log_softmax(-1)
            a0 = lg["own"][k].argmax(-1)
            draft_acc[k].append((dcodes[k] == tgt[k]).float().mean(1).cpu())
            for c in conds:
                lp = lg[c][k].log_softmax(-1)
                kl[c][k].append((lp0.exp() * (lp0 - lp)).sum(-1).mean(1).cpu())
                tv[c][k].append(0.5 * (lp0.exp() - lp.exp()).abs().sum(-1).mean(1).cpu())
                chg[c][k].append((lg[c][k].argmax(-1) != a0).float().mean(1).cpu())
                acc[c][k].append((lg[c][k].argmax(-1) == tgt[k]).float().mean(1).cpu())
                pt[c][k].append(lp.exp().gather(-1, tgt[k][..., None])[..., 0].mean(1).cpu())
        draft_l012_l34.append(l012_vs_l34(tok, contribs))
        zprev = sum(contribs[:3])
        for k in FINE:  # soft vs hard fine contributions of the natural drafts
            fl = fine_logits(model, tok, k, zprev, pkv)
            p = fl.softmax(-1)
            softhard[k]["entropy"].append((-(p * p.clamp_min(1e-12).log()).sum(-1)).mean(1).cpu())
            softhard[k]["maxp"].append(p.max(-1).values.mean(1).cpu())
            hard = embed(tok, k, dcodes[k])
            softhard[k]["rel_full"].append(((contribs[k] - hard).flatten(1).norm(dim=1) / hard.flatten(1).norm(dim=1)).cpu())
            for g in COARSE:
                d_ = tok.vq.to_level_grid(contribs[k] - hard, g).flatten(1).norm(dim=1)
                h_ = tok.vq.to_level_grid(hard, g).flatten(1).norm(dim=1)
                softhard[k]["rel_grid"][g].append((d_ / h_.clamp_min(1e-12)).cpu())
            zprev = zprev + contribs[k]
        dl.check(f"exp2 chunk {ci}")
    cat = lambda L: torch.cat(L).numpy()
    out = dict(target_is_recorded=round(float(np.mean(target_is_recorded)), 4), path_maxdiff_cached_vs_training=path_diff, levels={})
    for k in COARSE:
        da = cat(draft_acc[k])
        row = dict(draft_code_acc_vs_target=round(float(da.mean()), 4))
        a_own, p_own = cat(acc["own"][k]), cat(pt["own"][k])
        for c in conds:
            row[c] = dict(kl_from_own=round(float(cat(kl[c][k]).mean()), 5), tv_from_own=round(float(cat(tv[c][k]).mean()), 5),
                          argmax_changed=round(float(cat(chg[c][k]).mean()), 4),
                          acc_vs_target=round(float(cat(acc[c][k]).mean()), 4), p_target=round(float(cat(pt[c][k]).mean()), 4))
            if c != "own":
                row[c]["acc_minus_own_ci"] = boot_ci(cat(acc[c][k]) - a_own)
                row[c]["p_target_minus_own_ci"] = boot_ci(cat(pt[c][k]) - p_own)
        out["levels"][f"L{k}"] = row
    out["levels012_vs_levels34_natural_drafts"] = summarize_l012_vs_l34(draft_l012_l34)
    out["soft_vs_hard_fine"] = {f"L{k}": dict(entropy_nats=round(float(cat(v["entropy"]).mean()), 3), max_prob=round(float(cat(v["maxp"]).mean()), 4),
                                              max_entropy_nats=round(float(np.log(tok.vq.vocab[k])), 3),
                                              rel_diff_full_res=round(float(cat(v["rel_full"]).mean()), 4),
                                              rel_diff_pooled_to_grid={f"g{g}": round(float(cat(v["rel_grid"][g]).mean()), 4) for g in COARSE})
                                for k, v in softhard.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def l012_vs_l34(tok, contribs):
    """Per video and coarse grid g in 0..2: mean over cells of ||pool_g(levels 0..2 sum)|| and ||pool_g(levels 3..4 sum)|| and of their
    ratio (3..4 / 0..2), plus per-cell energies. Compares exactly the coarse block (0..2) with the fine block (3..4) at every grid."""
    c012, c34 = sum(contribs[:3]), sum(contribs[3:5])
    out = {}
    for g in COARSE:
        a = tok.vq.to_level_grid(c012, g).norm(dim=-1)
        b = tok.vq.to_level_grid(c34, g).norm(dim=-1)
        out[f"g{g}"] = dict(norm012=a.mean(1).cpu(), norm34=b.mean(1).cpu(), ratio=(b / a.clamp_min(1e-12)).mean(1).cpu(),
                            energy012=a.pow(2).mean(1).cpu(), energy34=b.pow(2).mean(1).cpu())
    return out


def summarize_l012_vs_l34(chunks):
    """chunks: list of l012_vs_l34 outputs -> means over videos."""
    return {g: {m: round(float(torch.cat([c[g][m] for c in chunks]).mean()), 4) for m in chunks[0][g]} for g in chunks[0]}


def flat_grads(grads, params, idx):
    """Concatenate gradients of params[idx] in that order; a missing gradient (None: the loss does not reach that parameter,
    e.g. an output head it does not use) is a zero block of the parameter's shape, so every vector has the same layout."""
    return torch.cat([(grads[i] if grads[i] is not None else torch.zeros_like(params[i])).detach().flatten().double() for i in idx])


def safe_cos(a, b):
    """Cosine similarity; None when either vector has zero norm (undefined)."""
    na, nb = a.norm(), b.norm()
    if na.item() == 0.0 or nb.item() == 0.0:
        return None
    return (a @ b / (na * nb)).item()


def r4(v):
    return None if v is None else round(v, 4)


def param_part(name):
    """backbone = shared transformer blocks; heads = output heads; inputs = input projection, embeddings, positions, prefix."""
    if name.startswith("tf."):
        return "backbone"
    if name.startswith("heads."):
        return "heads"
    return "inputs_embeddings"


def level_ce(logits, targets):
    return [F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t.reshape(-1)) for lg, t in zip(logits, targets)]


def exp3_one(name, model, teacher, tok, x, b4, gl, dev, dl, n_batches=8, sink=None):
    model.train()
    named = [(n_, p) for n_, p in model.named_parameters() if p.requires_grad]
    before = sum(p.detach().double().sum().item() for _, p in named)
    w = [model.rlens[k] ** (1 - model.alpha) for k in range(M + 1)]
    W = sum(w)
    keys = ("F", "R_full", "R_blind", "R_full_on", "R_full_cor", "R_full_L012", "R_full_L34", "R_rev_total")
    rows, prev = (sink if sink is not None else []), None
    for b in range(n_batches):
        s0 = 16 * b
        xb = x[s0:s0 + 16].to(dev)
        z_ctx, codes = encode_batch(tok, xb)
        torch.manual_seed(31_337 + b)
        losses = {}
        losses["F"] = model.loss(tok, z_ctx[:8], [c[:8] for c in codes])[0]
        sub = lambda a, bb: [c[a:bb] for c in codes]
        # full: 8..10 on-policy, 11..13 corrupted; blind: 14 on-policy, 15 corrupted (training's composition)
        c_on, t_on, _, _ = onpolicy(tok, teacher, z_ctx[8:11], xb[8:11].cpu(), b4[s0 + 8:s0 + 11], torch.from_numpy(gl[s0 + 8:s0 + 11]), 7 * b, "fp32")
        c_cor = corrupt_contribs(tok, sub(11, 14))
        lf_on = model.rev_logits(tok, c_on, "full", z_ctx=z_ctx[8:11])
        lf_cor = model.rev_logits(tok, c_cor, "full", z_ctx=z_ctx[11:14])
        ce_full = level_ce([torch.cat([a, c]) for a, c in zip(lf_on, lf_cor)], [torch.cat([a, c]) for a, c in zip(t_on, sub(11, 14))])
        losses["R_full"] = sum(wk * c for wk, c in zip(w, ce_full)) / W
        losses["R_full_L012"] = sum(w[k] * ce_full[k] for k in COARSE) / W
        losses["R_full_L34"] = sum(w[k] * ce_full[k] for k in FINE) / W
        losses["R_full_on"] = sum(wk * c for wk, c in zip(w, level_ce(lf_on, t_on))) / W
        losses["R_full_cor"] = sum(wk * c for wk, c in zip(w, level_ce(lf_cor, sub(11, 14)))) / W
        b_on, bt_on, _, _ = onpolicy(tok, teacher, z_ctx[14:15], xb[14:15].cpu(), b4[s0 + 14:s0 + 15], torch.from_numpy(gl[s0 + 14:s0 + 15]), 7 * b + 1, "fp32")
        b_cor = corrupt_contribs(tok, sub(15, 16))
        lb = model.rev_logits(tok, [torch.cat([a, c]) for a, c in zip(b_on, b_cor)], "blind", z_ctx=torch.cat([z_ctx[14:15], z_ctx[15:16]]))
        ce_b = level_ce(lb, [torch.cat([a, c]) for a, c in zip(bt_on, sub(15, 16))])
        losses["R_blind"] = sum(wk * c for wk, c in zip(w, ce_b)) / W
        losses["R_rev_total"] = (6 * losses["R_full"] + 2 * losses["R_blind"]) / 8
        params = [p for _, p in named]
        grads = {kk: torch.autograd.grad(losses[kk], params, retain_graph=True, allow_unused=True) for kk in keys}
        # shared = parameters reached by both the forward loss and the (total) revision loss; component losses that use only some
        # output heads (R_full_L012, R_full_L34) get zero-filled gradients there, same ordering for every vector
        shared = [i for i in range(len(named)) if grads["F"][i] is not None and grads["R_rev_total"][i] is not None]
        vec = lambda kk, idx=shared: flat_grads(grads[kk], params, idx)
        V = {kk: vec(kk) for kk in keys}
        row = dict(losses={kk: round(v.item(), 4) for kk, v in losses.items()},
                   norm={kk: round(V[kk].norm().item(), 4) for kk in keys},
                   cos={f"F|{kk}": r4(safe_cos(V["F"], V[kk])) for kk in keys if kk != "F"})
        row["cos"]["R_full_L012|R_full_L34"] = r4(safe_cos(V["R_full_L012"], V["R_full_L34"]))
        row["cos"]["R_full_on|R_full_cor"] = r4(safe_cos(V["R_full_on"], V["R_full_cor"]))
        groups, parts = {}, {}
        for i in shared:
            n_ = named[i][0]
            gname = ("heads_L012" if any(n_.startswith(f"heads.{k}.") for k in COARSE) else
                     "heads_L34" if any(n_.startswith(f"heads.{k}.") for k in FINE) else
                     ".".join(n_.split(".")[:3]) if n_.startswith("tf.") else n_.split(".")[0])
            groups.setdefault(gname, []).append(i)
            parts.setdefault(param_part(n_), []).append(i)
        row["cos_F_Rrev_by_group"] = {g: r4(safe_cos(vec("F", ix), vec("R_rev_total", ix))) for g, ix in sorted(groups.items())}
        # backbone (transformer) vs output heads vs input/embedding parameters, separately
        row["by_part"] = {pt_: dict(n_params=int(sum(params[i].numel() for i in ix)),
                                    norm={kk: round(vec(kk, ix).norm().item(), 4) for kk in keys},
                                    cos={f"F|{kk}": r4(safe_cos(vec("F", ix), vec(kk, ix))) for kk in keys if kk != "F"})
                          for pt_, ix in sorted(parts.items())}
        row["n_shared_params"] = int(sum(named[i][1].numel() for i in shared))
        row["n_only_F"] = int(sum(p.numel() for i, (_, p) in enumerate(named) if grads["F"][i] is not None and i not in shared))
        row["n_only_R"] = int(sum(p.numel() for i, (_, p) in enumerate(named) if grads["R_rev_total"][i] is not None and i not in shared))
        if prev is not None:
            row["noise_baseline"] = {f"{kk}(b)|{kk}(b-1)": r4(safe_cos(V[kk], prev[kk])) for kk in ("F", "R_full", "R_rev_total")}
        prev = {kk: V[kk].detach() for kk in ("F", "R_full", "R_rev_total")}
        rows.append(row)
        del grads, V, losses
        dl.check(f"exp3 {name} batch {b}")
    after = sum(p.detach().double().sum().item() for _, p in named)
    assert after == before, "parameters changed"
    model.eval()

    def agg(path):
        vals = [r for r in (_get(row, path) for row in rows) if r is not None]
        if not vals:
            return [None, None, 0]
        return [round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4), len(vals)]
    summ = dict(n_batches=n_batches, n_shared_params=rows[0]["n_shared_params"], n_only_F=rows[0]["n_only_F"], n_only_R=rows[0]["n_only_R"],
                norm={kk: agg(("norm", kk)) for kk in keys},
                weighted_norm={"F*8/16": round(agg(("norm", "F"))[0] * 8 / 16, 4), "R_full*6/16": round(agg(("norm", "R_full"))[0] * 6 / 16, 4),
                               "R_blind*2/16": round(agg(("norm", "R_blind"))[0] * 2 / 16, 4)},
                cos={c: agg(("cos", c)) for c in rows[0]["cos"]},
                cos_F_Rrev_by_group={g: agg(("cos_F_Rrev_by_group", g)) for g in rows[0]["cos_F_Rrev_by_group"]},
                by_part={pt_: dict(n_params=d["n_params"], norm={kk: agg(("by_part", pt_, "norm", kk)) for kk in keys},
                                   cos={c: agg(("by_part", pt_, "cos", c)) for c in d["cos"]})
                         for pt_, d in rows[0]["by_part"].items()},
                noise_baseline={c: agg(("noise_baseline", c)) for c in rows[1]["noise_baseline"]},
                losses={kk: agg(("losses", kk)) for kk in keys},
                note="values are [mean, sd, n] over batches")
    return summ, rows


def _get(d, path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


# ---------------------------------------------------------------------------------------------------------------------
def loss_weighting(model):
    w = [model.rlens[k] ** (1 - model.alpha) for k in range(M + 1)]
    wf = [n ** (1 - model.alpha) for n in model.lens]
    share_rev = [x / sum(w) for x in w]
    share_fwd = [x / sum(wf) for x in wf]
    obj = dict(forward=CFG["n_fwd"] / CFG["batch"], full=(CFG["n_full_on"] + CFG["n_full_cor"]) / CFG["batch"],
               blind=(CFG["n_blind_on"] + CFG["n_blind_cor"]) / CFG["batch"])
    return dict(
        formula="total = (8*L_fwd + 6*L_full + 2*L_blind)/16 per batch of 16; L_rev = sum_k w_k CE_k / sum_k w_k, w_k = l_k^(1-alpha), alpha=%s" % model.alpha,
        objective_share=obj,
        rev_level_weight_share={f"L{k}": round(s, 4) for k, s in enumerate(share_rev)},
        rev_share_levels_0_2=round(sum(share_rev[:3]), 4),
        fwd_level_weight_share={f"L{k}": round(s, 4) for k, s in enumerate(share_fwd)},
        share_of_whole_objective_on_revising_levels_0_2=round((obj["full"] + obj["blind"]) * sum(share_rev[:3]), 4),
        share_of_whole_objective_on_full_revision_level_0=round(obj["full"] * share_rev[0], 4),
        full_training_inputs="per batch 3 on-policy drafts (teacher = frozen gen_ncm_10k: levels 0-2 hard drawn codes, levels 3-4 SOFT expected "
                             "vectors) + 3 corrupted true videos (ALL levels 0-4 HARD codes, each replaced by a uniform random code with one "
                             "rho~U(0,1) per video, so fine levels are corrupted as much as coarse); at inference A2 drafts with its own "
                             "weights, so on-policy inputs are also off-policy w.r.t. the teacher",
        forward_training_inputs="forward loss: HARD (corrupted) true codes of levels 1..6 as inputs; at generation levels 3..7 are fed SOFT "
                                "(expected code vectors): the original NCM's train/test mismatch, inherited unchanged")


@torch.no_grad()
def pooling_stats(tok, codes, dev):
    """Per-token energy (mean squared norm per grid cell) of each level's contribution after area pooling to grids 0..2."""
    N = codes[0].shape[0]
    g = torch.Generator(device=dev).manual_seed(77)
    E = {f"g{gk}": {} for gk in COARSE}
    ratio = {f"g{gk}": [] for gk in COARSE}
    signal = {f"g{gk}": [] for gk in COARSE}
    full_energy = {}
    acc = {f"g{gk}": {f"L{j}": [] for j in range(M + 1)} for gk in COARSE}
    gt_l012_l34 = []
    for i in range(0, N, BS):
        sl = slice(i, i + BS)
        e = [embed(tok, j, codes[j][sl]) for j in range(M + 1)]
        gt_l012_l34.append(l012_vs_l34(tok, e))
        for j in range(M + 1):
            full_energy.setdefault(f"L{j}", []).append(e[j].pow(2).sum(1).mean((1, 2, 3)).cpu())
        for gk in COARSE:
            P = lambda z: tok.vq.to_level_grid(z, gk)
            for j in range(M + 1):
                acc[f"g{gk}"][f"L{j}"].append(P(e[j]).pow(2).sum(-1).mean(1).cpu())
            coarse = P(sum(e[:gk + 1])).norm(dim=-1)
            finer = P(sum(e[gk + 1:])).norm(dim=-1)
            ratio[f"g{gk}"].append((finer / coarse.clamp_min(1e-12)).mean(1).cpu())
            rnd = torch.randint(0, tok.vq.vocab[gk], codes[gk][sl].shape, device=dev, generator=g)
            signal[f"g{gk}"].append((P(e[gk] - embed(tok, gk, rnd)).norm(dim=-1) / coarse.clamp_min(1e-12)).mean(1).cpu())
    m = lambda L: round(float(torch.cat(L).mean()), 4)
    return dict(
        note="levels 0..4 of the RECORDED futures (true codes). energy = mean over cells of ||v||^2; full-res energy per position for reference",
        full_res_energy={j: m(v) for j, v in full_energy.items()},
        pooled_energy={gk: {j: m(v) for j, v in d.items()} for gk, d in acc.items()},
        finer_over_coarse_norm_at_coarse_tokens={gk: m(v) for gk, v in ratio.items()},
        finer_over_coarse_note="grid g: levels g+1..4 over levels 0..g (so levels 1-2 count as finer at grids 0-1); see levels012_vs_levels34",
        levels012_vs_levels34_ground_truth=summarize_l012_vs_l34(gt_l012_l34),
        corruption_signal_over_coarse_norm={gk: m(v) for gk, v in signal.items()},
        meaning="in full mode, the token of level k reads pool_k(sum of levels 0..4): ONE 64-d vector per cell, with no channel telling "
                "which part comes from which level; finer/coarse ratio = how much of that vector is fine-level information, "
                "corruption signal = how far a random code at level k moves the coarse part")


# ---------------------------------------------------------------------------------------------------------------------
def save_partial(res):
    """Progress record, kept separately from the final results (never overwrites diag_repr.json)."""
    tmp = PARTIAL + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, PARTIAL)


def main():
    if os.path.exists(OUT):
        print("results exist; not overwriting:", OUT); sys.exit(2)
    left = HARD_MIN - spent_min()
    if left <= 0.5:
        print("GPU limit reached; not starting"); sys.exit(2)
    # internal deadline from PROCESS START (imports and model loading included), 0.4 min margin; the hard 5-minute wall-clock kill is
    # enforced externally (run as: timeout -s KILL 300 python diag_repr.py); a killed run leaves the last diag_repr_partial_*.json
    dl = Deadline(left - 0.4 - (time.time() - T_START) / 60)
    dev = setup_gpu()
    res = dict(label="EXPLORATORY diagnostic (representation vs learning); no training, no parameter updates; G3 verdict (FAIL) stands",
               status="running", started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(T_START)),
               checkpoints=dict(A2=os.path.relpath(A2P, paths.HERE), init=os.path.relpath(START, paths.HERE)), stages_done=[])

    def stage(name, value=None):
        if value is not None:
            res[name] = value
        res["stages_done"].append(name)
        res["elapsed_sec"] = round(time.time() - T_START, 1)
        save_partial(res)
    code = 0
    try:
        save_partial(res)
        digits = load_digits(train=False)
        v, b4, gl = make_batch_state(np.random.default_rng(1234), digits, N_VAL)
        x = torch.from_numpy(v)
        assert torch.equal(x, eval_set("val", N_VAL, 15).float()), "validation set not reproduced"
        tok = load_tok(TOK, dev)
        a2, _ = load_rev(A2P, tok, dev)
        a2.eval().requires_grad_(True)
        with torch.no_grad():
            z_ctx, codes = encode_batch(tok, x[:N12].to(dev))
        stage("loss_weighting", loss_weighting(a2))
        stage("pooling", pooling_stats(tok, codes, dev))
        e1, checks = exp1(a2, tok, z_ctx, codes, dev, dl)
        res["checks"] = checks
        stage("exp1", e1)
        stage("exp2", exp2(a2, tok, x[:N12], b4[:N12], gl[:N12], z_ctx, codes, dev, dl))
        checks["exp2_path_maxdiff"] = res["exp2"]["path_maxdiff_cached_vs_training"]
        ok = all(checks[k] < 1e-4 for k in checks if k.startswith("blind")) and checks["exp2_path_maxdiff"] < 1e-3
        res["checks_ok"] = ok
        if not ok:
            raise RuntimeError(f"technical check failed: {checks}")
        teacher, _ = load_rev(START, tok, dev, init_only=True)
        teacher.eval().requires_grad_(False)
        init, _ = load_rev(START, tok, dev, init_only=True)
        xs, b4s, gls = x[N12:], b4[N12:], gl[N12:]
        res["exp3"] = {}
        for name, mdl in (("init", init), ("A2", a2)):
            rows = res["exp3"][f"{name}_per_batch"] = []   # filled batch by batch, so a stop keeps what was done
            summ, _ = exp3_one(name, mdl, teacher, tok, xs, b4s, gls, dev, dl, sink=rows)
            res["exp3"][name] = summ
            stage(f"exp3_{name}")
        res["status"] = "complete"
    except TimeoutError as e:
        res["status"], res["stopped"] = "incomplete_time", str(e)
        code = 3
    except Exception as e:  # any unexpected failure: recorded as an incomplete run, never as results
        res["status"], res["error"], res["traceback"] = "incomplete_error", repr(e), traceback.format_exc()
        code = 1
    finally:
        try:
            torch.cuda.synchronize()
            res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        except Exception as e:
            res["cuda_final_error"] = repr(e)
        sec = time.time() - T_START   # whole process wall time charged to the GPU budget (conservative)
        res["gpu_sec"] = round(sec, 1)
        res["elapsed_sec"] = round(sec, 1)
        if res["status"] == "complete":
            dump(res, "diag_repr.json")
            os.remove(PARTIAL)
        else:
            save_partial(res)
        ledger("diag_repr", sec)
    print(json.dumps({k: res[k] for k in res if k not in ("exp3", "traceback")}, indent=1, default=str)[:20000])
    if "traceback" in res:
        print(res["traceback"])
    for name in ("init", "A2"):
        print(json.dumps(res.get("exp3", {}).get(name, {}), indent=1))
    print("status:", res["status"], "| diag_repr GPU minutes:", round(spent_min(), 2))
    sys.exit(code)


if __name__ == "__main__":
    main()
