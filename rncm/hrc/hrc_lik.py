"""Likelihood, rate and predictability measures of an HRC model on fixed videos with keyed masks (no training RNG used).

lik_stats(model, ctx, codes, ids, seed) -> per-video arrays (nats per video unless noted):
  rec_full / rec_z1 / rec_z2 / rec_none   L_ARDM(v | c, plan visibility) with the SAME n_masks keyed ARDM masks per video
                                          (plan = posterior draw with keyed Gumbel noise)
  gain                                    rec_none - rec_full: posterior gain G (T2b; > 0 means the plan is informative)
  kl1_slot (n, K1), kl2_slot (n, K2)      KL(q || p_fac) per slot, lambda = 0 (T1: active slot = mean KL > 0.1)
  bound                                   rec_full + KL1 + KL2 >= -log p(v | c) (ARDM form)
  kl2_given_c_slot (n, K2)                KL(q(z2) || p(z2 | c)) with z1 HIDDEN (T5: how much z1 lowers z2's rate)
  ce_mask1 / ce_mask2                     CE (nats per slot) of the posterior draw under the within-level sampling prior
                                          p_mask with half of the level's slots visible (keyed); T7 compares with p_fac
  hit1 / hit2                             share of slots where p_fac's argmax equals the posterior draw
  rec_shuf_full / rec_z1_shuf / rec_z2_shuf
                                          (added 2026-12-30, v2 approval) the same L_ARDM with SHUFFLED posterior concepts:
                                          the plan of another video of the batch (donor = the previous row, z1.roll(1)),
                                          everything else matched (same context, same keyed masks, same target). Gains:
                                          gain_shuf = rec_shuf_full - rec_full, gain1_shuf = rec_z1_shuf - rec_z1,
                                          gain2_shuf = rec_z2_shuf - rec_z2 (> 0: the concepts carry information about
                                          THIS video, not just a typical-code effect); gain1 = rec_none - rec_z1,
                                          gain2 = rec_none - rec_z2, gain2_given_1 = rec_z1 - rec_full.
All passes run in fp32 on CPU and fp16 autocast on CUDA (as sampling)."""
import numpy as np
import torch
import torch.nn.functional as F

import hrc_common as H  # noqa: F401
import models as Mo
import s3sampler as SS
import hrc_model as HM
import hrc_sample as HS

TAG_LIK_MASK = 880


@torch.no_grad()
def ardm_masks_keyed(ids, seed, n_masks, dev):
    """(n_masks, B, 340) bool keyed ARDM masks: k ~ U{1..340} hidden positions per mask."""
    out = []
    for j in range(n_masks):
        u = SS.keyed(ids, seed, j, 0, TAG_LIK_MASK, (Mo.N_TOK + 1,), dev)
        k = (u[:, 0] * Mo.N_TOK).long().clamp_(0, Mo.N_TOK - 1) + 1
        out.append(u[:, 1:].argsort(1).argsort(1) < k[:, None])
    return torch.stack(out)


@torch.no_grad()
def rec_ardm(model, ctx, codes, z1, z2, z1_hid, z2_hid, masks):
    B = codes.shape[0]
    tot = torch.zeros(B, device=codes.device)
    for m in masks:
        lv, _, _ = HS.logits(model, ctx, codes, m, z1, z1_hid, z2, z2_hid)
        ce = F.cross_entropy(lv.reshape(-1, Mo.VOCAB), codes.reshape(-1), reduction="none").view(B, -1)
        tot += Mo.N_TOK * (ce * m).sum(1) / m.sum(1)
    return tot / len(masks)


@torch.no_grad()
def lik_stats(model, ctx, codes, ids, seed, n_masks=4):
    B, dev = ctx.shape[0], ctx.device
    z1, z2, lq1, lq2 = HS.posterior_plan(model, ctx, codes, ids, seed)
    masks = ardm_masks_keyed(ids, seed, n_masks, dev)
    no1 = torch.zeros_like(z1, dtype=torch.bool); no2 = torch.zeros_like(z2, dtype=torch.bool)
    out = {}
    for name, h1, h2 in (("full", no1, no2), ("z1", no1, ~no2), ("z2", ~no1, no2), ("none", ~no1, ~no2)):
        out[f"rec_{name}"] = rec_ardm(model, ctx, codes, z1, z2, h1, h2, masks)
    out["gain"] = out["rec_none"] - out["rec_full"]
    if B > 1:                                                              # shuffled concepts, matched randomness
        s1, s2 = z1.roll(1, 0), z2.roll(1, 0)
        for name, h1, h2 in (("shuf_full", no1, no2), ("z1_shuf", no1, ~no2), ("z2_shuf", ~no1, no2)):
            out[f"rec_{name}"] = rec_ardm(model, ctx, codes, s1, s2, h1, h2, masks)
        out["gain_shuf"] = out["rec_shuf_full"] - out["rec_full"]
        out["gain1_shuf"] = out["rec_z1_shuf"] - out["rec_z1"]
        out["gain2_shuf"] = out["rec_z2_shuf"] - out["rec_z2"]
    out["gain1"] = out["rec_none"] - out["rec_z1"]
    out["gain2"] = out["rec_none"] - out["rec_z2"]
    out["gain2_given_1"] = out["rec_z1"] - out["rec_full"]
    logq1, logq2 = F.log_softmax(lq1, -1), F.log_softmax(lq2, -1)
    lp1, _ = HS.plan_logprobs(model, ctx, z1, z2, ~no1, ~no2)                 # p_fac(z1 | c)
    _, lp2 = HS.plan_logprobs(model, ctx, z1, z2, no1, ~no2)                  # p_fac(z2 | c, z1)
    _, lp2c = HS.plan_logprobs(model, ctx, z1, z2, ~no1, ~no2)                # p(z2 | c), z1 hidden
    kl = lambda lq, lp: (lq.exp() * (lq - lp)).sum(-1)
    out["kl1_slot"], out["kl2_slot"], out["kl2_given_c_slot"] = kl(logq1, lp1), kl(logq2, lp2), kl(logq2, lp2c)
    out["bound"] = out["rec_full"] + out["kl1_slot"].sum(1) + out["kl2_slot"].sum(1)
    out["hit1"] = (lp1.argmax(-1) == z1).float().mean(1)
    out["hit2"] = (lp2.argmax(-1) == z2).float().mean(1)
    out["ce_fac1"] = -lp1.gather(-1, z1[..., None])[..., 0].mean(1)
    out["ce_fac2"] = -lp2.gather(-1, z2[..., None])[..., 0].mean(1)
    # within-level sampling prior with half of the level visible (keyed subset)
    vis1 = SS.keyed(ids, seed, 1, 0, TAG_LIK_MASK + 1, (HM.K1,), dev).argsort(1).argsort(1) < HM.K1 // 2
    vis2 = SS.keyed(ids, seed, 2, 0, TAG_LIK_MASK + 1, (HM.K2,), dev).argsort(1).argsort(1) < HM.K2 // 2
    lm1, _ = HS.plan_logprobs(model, ctx, z1, z2, ~vis1, ~no2)
    _, lm2 = HS.plan_logprobs(model, ctx, z1, z2, no1, ~vis2)
    nll1 = -lm1.gather(-1, z1[..., None])[..., 0]; nll2 = -lm2.gather(-1, z2[..., None])[..., 0]
    out["ce_mask1"] = (nll1 * ~vis1).sum(1) / (~vis1).sum(1)
    out["ce_mask2"] = (nll2 * ~vis2).sum(1) / (~vis2).sum(1)
    out["Hq1"] = -(logq1.exp() * logq1).sum(-1).mean(1)
    out["Hq2"] = -(logq2.exp() * logq2).sum(-1).mean(1)
    res = {k: v.float().cpu().numpy() for k, v in out.items()}
    res["z1"], res["z2"] = z1.cpu().numpy(), z2.cpu().numpy()
    return res


def summarize(res):
    s = {k: float(np.mean(v)) for k, v in res.items() if k not in ("z1", "z2") and np.ndim(v) == 1}
    for lv, K in (("1", HM.K1), ("2", HM.K2)):
        ps = res[f"kl{lv}_slot"].mean(0)
        s[f"kl{lv}_level"] = float(ps.sum())
        s[f"active{lv}"] = int((ps > 0.1).sum())
        s[f"active{lv}_share"] = float((ps > 0.1).mean())
    s["kl2_given_c_level"] = float(res["kl2_given_c_slot"].mean(0).sum())
    s["rate_reduction_z2_by_z1"] = s["kl2_given_c_level"] - s["kl2_level"]
    s["distinct_z1_tuples"] = int(len({tuple(r) for r in res["z1"]}))
    s["distinct_z1_codes"] = int(len(np.unique(res["z1"])))
    s["distinct_z2_codes"] = int(len(np.unique(res["z2"])))
    return s
