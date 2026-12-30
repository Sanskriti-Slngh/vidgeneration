"""HRC training objective (proposal §2.3 as revised after Stage 0; PROTOCOL_HRC.md §2). Fixed before any training.

Every row of a batch draws z ~ q(z | c, v) and takes ONE role; the whole batch is ONE forward of M (684 tokens per row)
plus one forward of E. Role counts per batch are deterministic (largest-remainder rounding of SHARES), roles are assigned
to rows by a random permutation. Each role's loss is the MEAN over its rows, times WEIGHTS[role]: the expected weight of
every term is therefore exactly WEIGHTS[role], independent of its share.

  role  share  visible to M                       loss (nats per video)                        gradient into E
  R     0.35   c, z1, z2; v at ARDM mask          L_ARDM(v | c, z1, z2)                        straight-through (z1, z2)
  R1    0.10   c, z1 (z2 hidden); v ARDM          L_ARDM(v | c, z1)          weight 0.25       straight-through (z1)
  R2    0.05   c, z2 (z1 hidden); v ARDM          L_ARDM(v | c, z2)          weight 0.10       straight-through (z2)
  R0    0.05   c only; v ARDM                     L_ARDM(v | c)              weight 0.10       none
  A     0.15   c only                             KL(q(z1) || p_fac(z1 | c)), free bits        exact (q1)
  B     0.15   c, z1 (z2, v hidden)               KL(q(z2) || p_fac(z2 | c, z1)), free bits    exact (q2); z1 input detached
  P     0.15   c; level l in {1, 2} (1/2 each):   CE(sg q, M) at masked slots of level l      none (inputs and targets
               l=1: z1 at ARDM mask, z2 hidden;                                                 detached)
               l=2: z1 visible, z2 at ARDM mask
  V     0.00   c, z2, v visible at rate 1 - t;    CE(sg q1, M) at masked z1 slots              none
               z1 at ARDM mask                    (coarse-given-fine; DISABLED in the primary run: interface only)

L_ARDM (the realizer term; PROTOCOL_HRC.md §2.2): k ~ U{1..N} positions of v hidden uniformly at random, N = 340;
estimate N * mean_{hidden i} CE_i. Its expectation is the any-order autoregressive bound (Uria et al. 2014; Hoogeboom et
al. 2022, ARDM): E[L_ARDM] = E_sigma[-log prod_t p(v_sigma(t) | v_sigma(<t))] >= -log E_sigma[prod_t ...] = -log p_mix(v).
It is the discrete-time form of the masked-diffusion bound with bounded weights N / k (the continuous MD4/MDLM 1/t
weighting has unbounded per-row weights). Units: nats per video, commensurate with the KL terms. Tested exactly on an
enumerable toy model (tests/test_hrc.py).
Training-only modifications that are NOT part of the bound (reported as such): 10% visible-code corruption of v in the
R-type rows (G-FLAT's recipe), free bits, the auxiliary R1 / R2 / R0 / P terms, straight-through gradients.

Free bits (lambda = 0.5 nats per slot): the KL's gradient is split. E receives d/dq of sum_i max(lambda, mean_rows
KL(q_i || sg p_i)) (Kingma et al. 2016, per slot over the minibatch); M's prior receives d/dp of mean_rows sum_i
KL(sg q_i || p_i) at every slot, so the prior is always trained. The logged and evaluated rate is the plain KL (lambda 0).

Scale: the total is divided by N = 340 (a constant: no effect on the minimizer or on the relative weights), so the
optimizer sees magnitudes like G-FLAT's per-token CE."""
import torch
import torch.nn.functional as F

import hrc_common as H  # noqa: F401
import models as Mo
import hrc_model as HM

ROLES = ("R", "R1", "R2", "R0", "A", "B", "P", "V", "RH")
SHARES = dict(R=0.35, R1=0.10, R2=0.05, R0=0.05, A=0.15, B=0.15, P=0.15, V=0.0, RH=0.0)
WEIGHTS = dict(R=1.0, R1=0.25, R2=0.10, R0=0.10, A=1.0, B=1.0, P=1.0, V=1.0, RH=0.25)
# Recipe v2 (2026-12-30, after the v1 runs collapsed at step 500: q deterministic and data-independent, prior hit ~1, gain
# <= 0; PROTOCOL_HRC.md §10). Two changes, both from earlier fixes in this codebase, nothing else:
#  (1) relaxed warm-up: for the first WARM steps the slot inputs are Gumbel-softmax rows (temperature annealed linearly
#      TAU0 -> TAU1) instead of hard straight-through draws, so E gets an unbiased gradient while M does not yet use z
#      (the latent_gen.LatVQ continuous warm-up of 2026-12-26 addressed the same collapse);
#  (2) role RH (share 0.10 taken from R, weight 0.25, auxiliary): v ENTIRELY hidden, z visible, so M must predict the
#      whole video from (c, z) (the PPL plan arms hid all of v in half of their realizer rows).
SHARES_V2 = dict(SHARES, R=0.25, RH=0.10)
RECIPES = dict(v1=dict(shares=SHARES, warm=0), v2=dict(shares=SHARES_V2, warm=1500, tau0=1.0, tau1=0.3))
LAMBDA = 0.5
CORRUPT = 0.1
N = Mo.N_TOK
REC_ROLES = ("R", "R1", "R2", "R0")
VIS = dict(R=(True, True), R1=(True, False), R2=(False, True), R0=(False, False))   # (z1 visible, z2 visible)


def role_counts(B, shares=None):
    shares = shares or SHARES
    raw = {r: shares.get(r, 0.0) * B for r in ROLES}                       # a role missing from shares has share 0
    n = {r: int(raw[r]) for r in ROLES}
    left = B - sum(n.values())
    for r in sorted(ROLES, key=lambda r: -(raw[r] - n[r]))[:left]:
        n[r] += 1
    return n


def assign_roles(B, device, shares=None):
    n = role_counts(B, shares)
    ids = torch.cat([torch.full((n[r],), i, dtype=torch.long) for i, r in enumerate(ROLES)]).to(device)
    return ids[torch.randperm(B, device=device)]


def ardm_mask(B, n, device):
    """(B, n) bool, k ~ U{1..n} positions hidden uniformly at random per row."""
    k = torch.randint(1, n + 1, (B,), device=device)
    return torch.rand(B, n, device=device).argsort(1).argsort(1) < k[:, None]


def gumbel_draw(logits):
    u = torch.rand_like(logits, dtype=torch.float32).clamp_(1e-20, 1 - 1e-7)
    return (logits.float() - torch.log(-torch.log(u))).argmax(-1)


def st_rows(q, z, C):
    """straight-through one-hot rows: forward one_hot(z), gradient of q."""
    oh = F.one_hot(z, C).to(q.dtype)
    return oh + q - q.detach()


def cat_kl(q, logq, logp):
    """per-slot KL(q || p) (..., C) -> (...)."""
    return (q * (logq - logp)).sum(-1)


def relaxed_rows(logits, tau):
    """Gumbel-softmax rows (soft, differentiable) and their argmax ids."""
    y = F.gumbel_softmax(logits.float(), tau=tau, hard=False)
    return y, y.argmax(-1)


def tau_at(recipe, step):
    """None after the warm-up (hard straight-through draws), else the annealed temperature."""
    R = RECIPES[recipe]
    if step is None or R["warm"] <= 0 or step > R["warm"]:
        return None
    return R["tau0"] + (R["tau1"] - R["tau0"]) * (step - 1) / max(1, R["warm"] - 1)


def step_loss(model, ctx, codes, compute=None, shares=None, return_parts=False, tau=None):
    """one training batch -> loss, stats (floats). compute: accumulates forward-pass units (1 = one M forward of the batch
    at 684 tokens; E's forward and every backward are counted separately in hrc_cost, not here)."""
    B, dev = codes.shape[0], codes.device
    role = assign_roles(B, dev, shares)
    is_ = {r: role == i for i, r in enumerate(ROLES)}

    # ---- posterior draws (every row; stage 2 conditions on the straight-through z1 rows)
    mem, csum = model.post.memory(ctx, codes)
    lq1 = model.post.logits1(mem, csum).float()
    logq1 = F.log_softmax(lq1, -1); q1 = logq1.exp()
    if tau is None:
        z1 = gumbel_draw(lq1)
        z1_st = st_rows(q1, z1, HM.C1)
    else:                                                                  # recipe v2 warm-up: relaxed rows
        z1_st, z1 = relaxed_rows(lq1, tau)
    lq2 = model.post.logits2(mem, csum, z1_st).float()
    logq2 = F.log_softmax(lq2, -1); q2 = logq2.exp()
    if tau is None:
        z2 = gumbel_draw(lq2)
        z2_st = st_rows(q2, z2, HM.C2)
    else:
        z2_st, z2 = relaxed_rows(lq2, tau)

    # ---- visibility per role
    v_mask = ardm_mask(B, N, dev)
    rec_rows = is_["R"] | is_["R1"] | is_["R2"] | is_["R0"] | is_["RH"]
    plan_rows = is_["A"] | is_["B"] | is_["P"] | is_["RH"]                # RH: v entirely hidden
    v_mask = torch.where(plan_rows[:, None], torch.ones_like(v_mask), v_mask)
    tv = torch.rand(B, device=dev)                                         # role V: v hidden at rate t
    v_mask = torch.where(is_["V"][:, None], torch.rand(B, N, device=dev) < tv[:, None], v_mask)
    lvl2 = torch.rand(B, device=dev) < 0.5                                 # role P target level
    m1 = ardm_mask(B, HM.K1, dev); m2 = ardm_mask(B, HM.K2, dev)
    allh1 = torch.ones(B, HM.K1, dtype=torch.bool, device=dev); noh1 = ~allh1
    allh2 = torch.ones(B, HM.K2, dtype=torch.bool, device=dev); noh2 = ~allh2

    def pick(spec, all_h, no_h, ardm):
        out = all_h.clone()
        for r, val in spec.items():
            sel = is_[r] if not isinstance(r, tuple) else is_[r[0]] & r[1]
            out = torch.where(sel[:, None], {"h": all_h, "v": no_h, "m": ardm}[val], out)
        return out
    pl1, pl2 = ("P", ~lvl2), ("P", lvl2)
    z1_hid = pick({"R": "v", "R1": "v", "R2": "h", "R0": "h", "A": "h", "B": "v", pl1: "m", pl2: "v", "V": "m", "RH": "v"}, allh1, noh1, m1)
    z2_hid = pick({"R": "v", "R1": "h", "R2": "v", "R0": "h", "A": "h", "B": "h", pl1: "h", pl2: "m", "V": "v", "RH": "v"}, allh2, noh2, m2)

    # ---- slot inputs: straight-through where E is trained through them (R-type rows); detached for B, P and V, so no
    # prior-fitting gradient ever reaches E (test free_bits_split_gradients; the PPL-3 lesson). In B, E's rate gradient
    # is the exact one through q(z2) (and through z1's straight-through rows inside E's stage 2).
    det1 = (is_["B"] | is_["P"] | is_["V"])[:, None, None]
    det2 = (is_["P"] | is_["V"])[:, None, None]
    z1_rows = torch.where(det1, z1_st.detach(), z1_st)
    z2_rows = torch.where(det2, z2_st.detach(), z2_st)
    v_in = Mo.corrupt(codes, v_mask, CORRUPT)
    v_in = torch.where(rec_rows[:, None], v_in, codes)                     # corruption in R-type rows only
    lv, l1, l2 = model.forward_hrc(ctx, v_in, v_mask, model.embed_z(0, z1_rows), z1_hid, model.embed_z(1, z2_rows), z2_hid)
    if compute is not None:
        compute["units"] = compute.get("units", 0.0) + 3.0

    # ---- realizer terms (nats per video)
    ce_v = F.cross_entropy(lv.float().reshape(-1, Mo.VOCAB), codes.reshape(-1), reduction="none").view(B, N)
    vm = v_mask.float()
    rec = N * (ce_v * vm).sum(1) / vm.sum(1).clamp_min(1)

    # ---- rates (A: level 1; B: level 2) with split gradients and free bits
    logp1 = F.log_softmax(l1.float(), -1); logp2 = F.log_softmax(l2.float(), -1)
    kl1_e = cat_kl(q1, logq1, logp1.detach())                              # (B, K1): gradient to E only
    kl1_m = cat_kl(q1.detach(), logq1.detach(), logp1)                     # (B, K1): gradient to M only
    kl2_e = cat_kl(q2, logq2, logp2.detach())
    kl2_m = cat_kl(q2.detach(), logq2.detach(), logp2)

    def rate_term(sel, kl_e, kl_m):
        if not sel.any():
            return kl_e.sum() * 0, kl_e.new_zeros(kl_e.shape[1])
        per_slot = kl_e[sel].mean(0)                                       # (K,) batch mean over the role's rows
        fb = torch.clamp(per_slot, min=LAMBDA).sum()                       # max(lambda, KL_i); value >= KL
        return fb + kl_m[sel].sum(1).mean(), per_slot.detach()

    t_a, ps1 = rate_term(is_["A"], kl1_e, kl1_m)
    t_b, ps2 = rate_term(is_["B"], kl2_e, kl2_m)

    # ---- within-level sampling prior (P) and coarse-given-fine (V): CE(sg q, M) at masked slots
    ce1 = -(q1.detach() * logp1).sum(-1)                                   # (B, K1)
    ce2 = -(q2.detach() * logp2).sum(-1)

    def masked_mean(ce, hid, sel, K):
        h = hid.float() * sel.float()[:, None]
        return (K * (ce * h).sum(1) / h.sum(1).clamp_min(1))               # (B,) nats per level-video
    p_row = torch.where(lvl2, masked_mean(ce2, z2_hid, is_["P"], HM.K2), masked_mean(ce1, z1_hid, is_["P"], HM.K1))
    v_row = masked_mean(ce1, z1_hid, is_["V"], HM.K1)

    def mean_of(x, sel):
        return x[sel].mean() if sel.any() else x.sum() * 0
    terms = dict(R=mean_of(rec, is_["R"]), R1=mean_of(rec, is_["R1"]), R2=mean_of(rec, is_["R2"]), R0=mean_of(rec, is_["R0"]),
                 RH=mean_of(rec, is_["RH"]),
                 A=t_a, B=t_b, P=mean_of(p_row, is_["P"]), V=mean_of(v_row, is_["V"]))
    loss = sum(WEIGHTS[r] * terms[r] for r in ROLES if (shares or SHARES).get(r, 0.0) > 0) / N

    with torch.no_grad():
        kl1 = (q1 * (logq1 - logp1)).sum(-1)[is_["A"]].sum(1).mean().item() if is_["A"].any() else float("nan")
        kl2 = (q2 * (logq2 - logp2)).sum(-1)[is_["B"]].sum(1).mean().item() if is_["B"].any() else float("nan")
        st = dict(rec_R=terms["R"].item() / N, rec_R1=terms["R1"].item() / N, rec_R2=terms["R2"].item() / N,
                  rec_R0=terms["R0"].item() / N, rec_RH=terms["RH"].item() / N, kl1=kl1, kl2=kl2, prior_P=terms["P"].item(),
                  active1=int((ps1 > 0.1).sum()), active2=int((ps2 > 0.1).sum()),
                  Hq1=float(-(q1 * logq1).sum(-1).mean()), Hq2=float(-(q2 * logq2).sum(-1).mean()),
                  distinct_z1=int(torch.unique(z1).numel()), distinct_z2=int(torch.unique(z2).numel()))
    if return_parts:
        return loss, st, dict(terms=terms, role=role, z1=z1, z2=z2, q1=q1, q2=q2, v_mask=v_mask, z1_hid=z1_hid, z2_hid=z2_hid)
    return loss, st
