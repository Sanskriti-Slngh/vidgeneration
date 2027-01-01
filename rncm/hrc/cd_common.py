"""Context-dependent dependencies (CONTEXT_DEPENDENT_DEPENDENCIES_DESIGN.md): shared library for CD0 (dense-model check)
and the GPU-acceleration benchmark. No GPU code path of its own; every plan pass here is fp32 (autocast disabled), so
CPU and GPU compute the same quantity.

  plan_forward_split  the gated single-hop plan forward of hrc_sd.SDGen.forward_plan, with SEPARATE hidden sets for
                      the concepts' own tokens and for the value tokens other concepts read. With own = val it is
                      exactly forward_plan (test cd_split_equals_plan_lp).
  fast_dep_info       hrc_sd_eval.dep_info's map I[b, i, j] = KL(p(z_j | c, z_{-j}) || p(z_j | c, z_{-{i,j}})) in
                      1 + 24 passes instead of 24 + 276. Exact, because concept query j reads only the context, its own
                      token and the constant value tokens: hiding slot i for target j needs only i's VALUE token
                      hidden and j's OWN token hidden, and every target can be read off the same pass.
  sample_prior        E2's f22 schedule (hrc_sd_eval.fixed22, same keys, tags and orders) on the dense plan prior, fp32
  rmce_rows           RM-CE (S1 estimator) under per-row graphs, or per-(row, mask) graphs, fp32
  prepass_states      concept-query states with every concept edge closed and every slot hidden (leak-free)
  graphs              topk_graph, count_graph, vis_graph"""
import numpy as np
import torch
import torch.nn.functional as F

import hrc_common as H  # noqa: F401
import hrc_model as HM
import hrc_sample as HS
import hrc_sd as SD
import s3sampler as SS

S, K1 = SD.S, HM.K1
OFF = SD.OFFDIAG


def plan_forward_split(m, ctx, z, own_hid, val_hid, g, return_h=False):
    """z (B, S) long; own_hid / val_hid (B, S) bool; g (B, S, S). -> log-probs (B, S, C) fp32 (or final states)."""
    with torch.autocast("cuda", enabled=False):
        ctx = ctx.float()
        x_ctx, _ = m.ctx_summary(ctx)
        toks, vals = [], []
        for lvl, sl in enumerate((slice(0, K1), slice(K1, S))):
            zin = m.embed_z(lvl, z[:, sl]).float()
            mk = m.z_emb[lvl][-1].to(zin.dtype).expand_as(zin)
            base = m.z_pos[lvl] + m.z_type[lvl]
            toks.append(torch.where(own_hid[:, sl, None], mk, zin) + base)
            vals.append(torch.where(val_hid[:, sl, None], mk, zin) + base)
        t0 = torch.cat([toks[0].to(x_ctx.dtype), toks[1].to(x_ctx.dtype)], 1)
        u = torch.cat([vals[0].to(x_ctx.dtype), vals[1].to(x_ctx.dtype)], 1)
        x = torch.cat([x_ctx, t0], 1)
        mask = SD.plan_mask(g)
        for b in m.tf.blocks:
            x = x + SD.gated_attn(b, x, u, mask)
            x = x + b.mlp(b.ln2(x))
        h = m.tf.ln_f(x)
        if return_h:
            return h[:, HM.N_CTX:]
        l1, l2 = m.z_head[0](h[:, HM.N_CTX:HM.N_CTX + K1]), m.z_head[1](h[:, HM.N_CTX + K1:])
        return F.log_softmax(torch.cat([l1, l2], 1).float(), -1)


def plan_lp(m, ctx, z, hid, g):
    """fp32 equivalent of hrc_sd.plan_lp (own = value hidden set)."""
    return plan_forward_split(m, ctx, z, hid, hid, g)


def dense_rows(B, device):
    return torch.ones(B, S, S, device=device)


@torch.no_grad()
def fast_dep_info(m, ctx, z, rows=800):
    """I (B, S, S), diagonal nan. 25 passes per context, batched (rows = contexts x passes per forward)."""
    B, dev = ctx.shape[0], ctx.device
    P = S + 1                                                          # pass 0: nothing hidden; pass 1 + i: value i hidden
    val = torch.zeros(P, S, dtype=torch.bool, device=dev)
    val[1:] = torch.eye(S, dtype=torch.bool, device=dev)
    own = torch.ones(S, dtype=torch.bool, device=dev)
    lp = torch.empty(B, P, S, SD.CZ, device=dev)
    per = max(1, rows // P)
    for a in range(0, B, per):
        b = min(B, a + per)
        n = b - a
        cc = ctx[a:b].repeat_interleave(P, 0)
        zz = z[a:b].repeat_interleave(P, 0)
        vh = val.repeat(n, 1)
        oh = own.expand(n * P, S)
        lp[a:b] = plan_forward_split(m, cc, zz, oh, vh, dense_rows(n * P, dev)).view(n, P, S, SD.CZ)
    single = lp[:, 0]                                                  # (B, S, C): p(z_j | c, z_{-j})
    pair = lp[:, 1:]                                                   # (B, i, S, C): p(z_j | c, z_{-{i, j}})
    I = (single.exp()[:, None] * (single[:, None] - pair)).sum(-1).clamp_min(0)     # (B, i, j)
    I[:, torch.arange(S), torch.arange(S)] = float("nan")
    return I


@torch.no_grad()
def sample_prior(m, ctx, ids, s_seed, T=1.0):
    """hrc_sd_eval.fixed22 on the dense plan prior, fp32. The keyed noise (orders and Gumbel uniforms) is ALWAYS drawn
    by CPU generators, so a run on CPU and on GPU uses the same noise; only the logits' floating point can differ.
    (torch's CUDA and CPU generators give different streams for one seed.)"""
    B, dev = ctx.shape[0], ctx.device
    g = dense_rows(B, dev)
    kd = SS.KeyDraw(ids.cpu(), s_seed, "cpu")
    z = torch.zeros(B, S, dtype=torch.long, device=dev)
    hid = torch.ones(B, S, dtype=torch.bool, device=dev)
    for lvl, (K, off, counts, a, tag) in enumerate(((HM.K1, 0, HS.Z1_COUNTS, 11, HS.TAG_Z1), (HM.K2, HM.K1, HS.Z2_COUNTS, 12, HS.TAG_Z2))):
        o = kd.perm(K, a=a).to(dev)
        done = 0
        for j, c in enumerate(counts):
            pk = torch.zeros(B, S, dtype=torch.bool, device=dev)
            pk[:, off:off + K] = torch.zeros(B, K, dtype=torch.bool, device=dev).scatter_(1, o[:, done:done + c], True)
            lp = plan_lp(m, ctx, z, hid, g)
            draw = torch.zeros_like(z)
            draw[:, off:off + K] = kd.gumbel(lp[:, off:off + K].cpu(), tag, j + 1, T=T).to(dev)
            z = torch.where(pk, draw, z); hid = hid & ~pk; done += c
    return z


@torch.no_grad()
def zstar(m, ctx, codes):
    with torch.autocast("cuda", enabled=False):
        _, aq2, az1 = m.posterior_logits(ctx.float(), codes)
    return torch.cat([az1, aq2.argmax(-1)], 1)


@torch.no_grad()
def rmce_rows(m, ctx, zs, masks, g):
    """masks (B, n_masks, S) True = hidden; g (B, S, S) or (B, n_masks, S, S). -> (B, n_masks) nats."""
    out = torch.zeros(ctx.shape[0], masks.shape[1], device=ctx.device)
    for k in range(masks.shape[1]):
        hid = masks[:, k].to(ctx.device)
        gk = g[:, k] if g.dim() == 4 else g
        gk = gk.clone()
        gk[:, ~OFF.to(ctx.device)] = 1.0
        ce = -plan_lp(m, ctx, zs, hid, gk).gather(-1, zs[..., None])[..., 0]
        out[:, k] = S * (ce * hid).sum(1) / hid.sum(1)
    return out


@torch.no_grad()
def prepass_states(m, ctx):
    """(B, S, D): final concept states with every slot hidden and every concept edge closed (reads only c)."""
    B, dev = ctx.shape[0], ctx.device
    hid = torch.ones(B, S, dtype=torch.bool, device=dev)
    return plan_forward_split(m, ctx, torch.zeros(B, S, dtype=torch.long, device=dev), hid, hid,
                              torch.zeros(B, S, S, device=dev), return_h=True)


# ------------------------------------------------------------------------------------------------ graphs (numpy)
def topk_graph(score, k):
    """score (..., S, S) -> binary graphs with the k largest off-diagonal entries (ties -> lower flat index), like
    hrc_sd_precheck.measured_graph."""
    sc = np.where(OFF.numpy(), np.nan_to_num(score, nan=-np.inf), -np.inf)
    flat = sc.reshape(-1, S * S)
    out = np.zeros_like(flat, dtype=np.float32)
    idx = np.arange(S * S)
    for r in range(len(flat)):
        order = np.lexsort((idx, -flat[r]))[:k]
        out[r, order] = 1.0
    return out.reshape(sc.shape)


def count_graph(global_score, counts):
    """per target j, the counts[b, j] highest-scoring sources under ONE global score (S, S). counts (B, S)."""
    gs = np.where(OFF.numpy(), global_score, -np.inf)
    order = np.argsort(-gs, axis=0, kind="stable")                    # per target column: sources by score
    out = np.zeros((len(counts), S, S), np.float32)
    for b in range(len(counts)):
        for j in range(S):
            out[b, order[:int(counts[b, j]), j], j] = 1.0
    return out


def vis_graph(global_score, masks, k, effective=False):
    """per (row, mask): top-k of the global score among edges with a VISIBLE source (effective: and a hidden target).
    masks (B, n, S) True = hidden. -> (B, n, S, S)."""
    B, n, _ = masks.shape
    gs = np.where(OFF.numpy(), global_score, -np.inf)
    out = np.zeros((B, n, S, S), np.float32)
    idx = np.arange(S * S)
    for b in range(B):
        for t in range(n):
            vis = ~masks[b, t]
            ok = vis[:, None] & (masks[b, t][None, :] if effective else np.ones((1, S), bool))
            sc = np.where(ok, gs, -np.inf).ravel()
            kk = min(k, int(np.isfinite(sc).sum()))
            order = np.lexsort((idx, -sc))[:kk]
            out[b, t].flat[order] = 1.0
    return out
