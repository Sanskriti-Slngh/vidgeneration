"""Approach D for SD-HRC: library (APPROACH_D_DESIGN.md, APPROACH_D_PREREGISTRATION.md, APPROACH_D_IMPLEMENTATION_PLAN.md).
Approved by the user on 2027-01-01 for up to 1.90 union GPU-hours (option A; 2.20 after run 1), with the conditions
recorded in APPROACH_D_PREREGISTRATION.md §0. Status 2027-01-01: D1 complete (reading R2, results/hrc/sd_d/d1.json);
D3 / ADAPT not run (not authorized); see APPROACH_D_POSTMORTEM.md. No GPU code path of its own: the trainer, evaluator and runner import this.

Contents
  graphs       graph_for(arm, seed): MEAS (D0 measured_0.20), RANDB (block-matched random), RANDU (D0 random_0.20_0),
               DENSE, EMPTY; graph_hash
  encoder      freeze_encoder (post.* requires_grad False; PostEnc has no buffers), module_hash (parameters + buffers)
  objective    rmce_step_loss: video rows as S1 (dense forward_hrc, posterior samples), plan rows = RM rows on z*
  ADAPT        AdaptState: hard-concrete gates initialized at the measured graph, Lagrangian density constraint
  estimator    rmce_gates: S1's RM-CE estimator (8 masks, pm_masks_for) under per-context gates
  compute      D_LIMIT_H and the per-phase estimates; d_budget_check"""
import hashlib, os
import numpy as np
import torch
import torch.nn.functional as F

import hrc_common as H
import models as Mo
import hrc_model as HM
import hrc_loss as HL
import hrc_sd as SD

S, K1 = SD.S, HM.K1
OFF = SD.OFFDIAG
ARMS = ("MEAS", "RANDB", "RANDU", "DENSE", "EMPTY", "ADAPT")
D1_ARMS = ("MEAS", "RANDB", "DENSE", "EMPTY")          # option A (RANDU only under option B: not approved)
SEEDS = (40, 41)
RHO = 0.20
N_EDGES = int(round(RHO * S * (S - 1)))                # 110
assert N_EDGES == 110
BLOCKS = ((0, K1, 0, K1), (0, K1, K1, S), (K1, S, 0, K1), (K1, S, K1, S))   # z1->z1, z1->z2, z2->z1, z2->z2 (G[src, dst])
BLOCK_NAMES = ("z1z1", "z1z2", "z2z1", "z2z2")
SEED_RANDB = 66_000

# training (PREREGISTRATION §2-§3)
D_STEPS, WARM, LR_TRUNK, LR_GATE, CLIP, BATCH = 1000, 100, 1.2e-4, 3e-3, 1.0, 32
W_PLAN = 3.0
PLAN_ROLES = ("A", "B", "P")            # the rows recipe v2 assigns to A, B, P: 5 + 5 + 5 = 15 of 32 (see §0 note)
VIDEO_ROLES = ("R", "R1", "R2", "R0", "RH")
B_IN, B_OUT, ETA_MU = 3.0, -3.0, 0.05
VAL_STEPS = (250, 500, 750, 1000)
DAMAGE_NATS = 10.0                       # decoder-damage rule: decided once at the final step (amendment 1; the
                                         # original §7.4 trigger at steps 250 / 500 was replaced after run 1)
DENS_VALID, DENS_FINAL = (0.10, 0.30), (0.15, 0.25)
STREAM = lambda seed: 1000 * int(seed) + 700

# contexts (dev2; PREREGISTRATION §4)
DISC = range(0, 256)
PRIMARY = range(1280, 2048)
SECONDARY = range(256, 1280)
COV_IDS, K_COV = range(1280, 1408), 16
STRUCT_IDS = range(256, 384)
# keys
PLAN_KEYS, REAL_KEYS = (80_001, 80_002, 80_003), (80_501, 80_502, 80_503)
REAL2_KEY, XDEC_KEY, COV_PLAN_KEY, COV_REAL_KEY = 80_511, 80_601, 80_011, 80_611
SEED_PM = 62_001                          # S1's RM-CE masks

# compute (PREREGISTRATION §8, option A, approved 2027-01-01 at 1.90 h; raised to 2.20 h in the user's rerun instruction
# of 2027-01-01 after run 1, "Verify the 2.2-hour cap")
LEDGER_AT_APPROVAL_H = 9.3672
CAP_D_H = 2.20
D_LIMIT_H = round(LEDGER_AT_APPROVAL_H + CAP_D_H, 4)    # 11.5672
EST_H = dict(train_window=0.25,          # measured in run 1: 0.806 s/step + 5 validations, 2 jobs concurrent
              eval_seed=0.30, struct=0.02, adapt_window=0.21, adapt_eval=0.12)

MARK = os.path.join(H.RUNS, "SD_D_APPROVED")
ROOT = os.path.join(H.RUNS, "sd_d")
RES = os.path.join(H.RES, "sd_d")
SD1_ROOT = os.path.join(H.RUNS, "sd_s1")
SDD_GEN = lambda seed, models=H.RUNS: os.path.join(models, f"gen_SDd_s{seed}", "gen.pt")


def arm_name(arm, seed):
    return f"{arm}_s{seed}"


def mode_of(arm):
    return "learned" if arm == "ADAPT" else "fixed"


def d_budget_check(total_h, est_h, limit_h=None):
    limit_h = D_LIMIT_H if limit_h is None else limit_h
    ok = float(total_h) + float(est_h) <= float(limit_h) + 1e-9
    return ok, f"ledger {float(total_h):.3f} h + estimate {float(est_h):.3f} h {'<=' if ok else '>'} D limit {float(limit_h):.4f} h"


def require_d_approval(what, est_h, total_fn=None, mark=None):
    """GPU refusal: Phase B marker, the Approach D marker, and ledger + estimate <= D_LIMIT_H."""
    H.require_gpu_approval(what)
    mark = mark or MARK
    if not os.path.exists(mark):
        raise SystemExit(f"refused: {what}: {mark} missing (Approach D not approved)")
    ok, msg = d_budget_check((total_fn or H.C.ledger.total)(), est_h)
    if not ok:
        raise SystemExit(f"refused: {what}: {msg} (APPROACH_D_PREREGISTRATION.md §7.1)")
    return msg


LIMIT_EXIT = 6


def over_limit(total_fn=None, limit_h=None):
    """mid-job hard cap: True if the ledger already exceeds D_LIMIT_H (checked at every ledger tick of a D job)."""
    return float((total_fn or H.C.ledger.total)()) > float(D_LIMIT_H if limit_h is None else limit_h) + 1e-9


def check_ids(ids, allowed=None):
    """integrity: no evaluation context may come from discovery (0..255); optionally ids must lie in `allowed`."""
    ids = [int(i) for i in ids]
    if min(ids) < 256:
        raise ValueError(f"integrity: evaluation context {min(ids)} < 256 (discovery contexts; PREREGISTRATION §7.3)")
    if allowed is not None and not set(ids) <= set(allowed):
        raise ValueError("integrity: contexts outside the preregistered set")
    return ids


# ------------------------------------------------------------------------------------------------ graphs
def seed_index(seed):
    return SEEDS.index(int(seed))


def block_counts(G):
    G = torch.as_tensor(G)
    return {n: int(G[a:b, c:d].sum()) for n, (a, b, c, d) in zip(BLOCK_NAMES, BLOCKS)}


def block_random(G, seed):
    """uniform random graph with exactly G's edge count in each of the four level blocks (no diagonal)."""
    g = torch.Generator().manual_seed(int(seed))
    out = torch.zeros(S, S)
    for (a, b, c, d) in BLOCKS:
        cells = [(i, j) for i in range(a, b) for j in range(c, d) if i != j]
        n = int(torch.as_tensor(G)[a:b, c:d].sum())
        for t in torch.randperm(len(cells), generator=g)[:n].tolist():
            out[cells[t]] = 1.0
    return out


def d0_stored(seed, root=SD1_ROOT):
    Z = np.load(os.path.join(root, f"SDd_s{seed}", "precheck_D0.npz"))
    return {str(k): torch.as_tensor(Z["graphs"][t]) for t, k in enumerate(Z["graph_names"])}, int(Z["n_disc"])


def graph_for(arm, seed, root=SD1_ROOT):
    """the registered (24, 24) graph of an arm (G[i, j] = edge i -> j). MEAS and RANDU are recomputed from the discovery
    map (struct.npz, contexts 0..255) and asserted equal to D0's stored copies; ADAPT's registered graph is its
    initialization (MEAS)."""
    import hrc_sd_precheck as D0
    st = np.load(os.path.join(root, f"SDd_s{seed}", "struct.npz"))
    I, n = st["I"], int(st["n"])
    assert n == 256 and I.shape[0] == 256, "discovery map must cover exactly dev2 0..255"
    stored, n_disc = d0_stored(seed, root)
    assert n_disc == 256
    meas = D0.measured_graph(I, RHO)
    assert torch.equal(meas, stored[f"measured_{RHO:.2f}"]), "MEAS differs from D0's stored graph"
    if arm in ("MEAS", "ADAPT"):
        return meas
    if arm == "RANDB":
        return block_random(meas, SEED_RANDB + 1000 * seed_index(seed))
    if arm == "RANDU":
        g = D0.random_graphs(RHO, seed, D0.DENS.index(RHO))[0]
        assert torch.equal(g, stored[f"random_{RHO:.2f}_0"]), "RANDU differs from D0's stored graph"
        return g
    if arm == "DENSE":
        return OFF.float().clone()
    if arm == "EMPTY":
        return torch.zeros(S, S)
    raise ValueError(arm)


def graph_hash(G):
    return hashlib.sha1((torch.as_tensor(G) > 0).to(torch.int8).numpy().tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ encoder
def freeze_encoder(model):
    """freeze the concept encoder and codebook heads (post.*): requires_grad False. PostEnc has no buffers (asserted).
    The trainer builds its optimizer from parameters with requires_grad only. -> frozen parameter names."""
    assert not list(model.post.named_buffers()), "PostEnc has buffers: freezing would need more than requires_grad"
    names = []
    for n, p in model.post.named_parameters():
        p.requires_grad_(False)
        names.append("post." + n)
    return names


def module_hash(mod, prefix=""):
    """sha1 over every parameter and buffer (name, dtype, shape, bytes) of a module, sorted by name."""
    h = hashlib.sha1()
    items = sorted(list(mod.named_parameters()) + list(mod.named_buffers()), key=lambda t: t[0])
    for n, t in items:
        if not n.startswith(prefix):
            continue
        x = t.detach().cpu().contiguous()
        h.update(n.encode()); h.update(str(x.dtype).encode()); h.update(str(tuple(x.shape)).encode())
        h.update(x.view(torch.uint8).numpy().tobytes() if x.numel() else b"")
    return h.hexdigest()


def encoder_hash(model):
    return module_hash(model.post)


# ------------------------------------------------------------------------------------------------ ADAPT
class AdaptState:
    """Lagrangian density constraint: loss + mu * (rho_hat - RHO), rho_hat = expected density (mean P(open) over the
    552 off-diagonal edges and the rows); dual ascent mu <- mu + ETA_MU * (sampled density - RHO) after every step
    (two-sided: mu may become negative). mu_0 = 0."""
    def __init__(self, rho=RHO, eta=ETA_MU, mu=0.0):
        self.rho, self.eta, self.mu = float(rho), float(eta), float(mu)

    def term(self, rho_hat):
        return self.mu * (rho_hat - self.rho)

    def update(self, density_sampled):
        self.mu += self.eta * (float(density_sampled) - self.rho)
        return self.mu

    def state_dict(self):
        return dict(rho=self.rho, eta=self.eta, mu=self.mu)

    def load_state_dict(self, d):
        self.rho, self.eta, self.mu = float(d["rho"]), float(d["eta"]), float(d["mu"])


def init_adapt_gates(model, G):
    """gate logits b_ij = B_IN on the measured edges, B_OUT elsewhere; the context term starts at 0 (w = 0)."""
    with torch.no_grad():
        model.gate.b.copy_(torch.where(torch.as_tensor(G) > 0, torch.full((S, S), B_IN), torch.full((S, S), B_OUT)))
        model.gate.w.zero_()


# ------------------------------------------------------------------------------------------------ objective
def zstar(model, ctx, codes):
    """posterior-argmax codes z* (B, S), fp32, exactly hrc_sd_eval.zstar_only."""
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        _, aq2, az1 = model.posterior_logits(ctx.float(), codes)
    return torch.cat([az1, aq2.argmax(-1)], 1)


def rm_masks(n, device, gen=None):
    """(n, S) bool: |H| ~ U{1..S}, H uniform given |H| (S1's estimator distribution)."""
    if gen is None:
        k = torch.randint(1, S + 1, (n,), device=device)
        return torch.rand(n, S, device=device).argsort(1).argsort(1) < k[:, None]
    k = torch.randint(1, S + 1, (n,), generator=gen)
    return (torch.rand(n, S, generator=gen).argsort(1).argsort(1) < k[:, None]).to(device)


def rm_rows_ce(model, ctx, zs, hid, g):
    """per-row RM loss S / |H| * sum_{j in H} -log p_G(z*_j | c, z*_{H^c}) (with gradients). -> (n,)"""
    p1, p2 = model.forward_plan(ctx, model.embed_z(0, zs[:, :K1]), hid[:, :K1], model.embed_z(1, zs[:, K1:]), hid[:, K1:], g)
    lp = F.log_softmax(torch.cat([p1, p2], 1).float(), -1)
    ce = -lp.gather(-1, zs[..., None])[..., 0]
    return S * (ce * hid).sum(1) / hid.sum(1)


def rmce_step_loss(model, ctx, codes, mode, shares=None, w_plan=W_PLAN, adapt=None, return_parts=False):
    """one training loss. Every random draw (roles, posterior samples, video masks and corruption, RM masks) happens
    before the graph is used and does not depend on it; the only graph-dependent draws are ADAPT's hard-concrete noise.
    Video rows (R, R1, R2, R0, RH): dense forward_hrc on posterior samples, as S1 (encoder frozen: no gradient reaches
    it). Plan rows (A, B, P): RM rows on z* with hard targets. No KL rows, no leave-few-out rows, no L0 price."""
    shares = shares or HL.RECIPES["v2"]["shares"]
    B, dev = codes.shape[0], codes.device
    role = HL.assign_roles(B, dev, shares)
    is_ = {r: role == i for i, r in enumerate(HL.ROLES)}
    with torch.no_grad():
        mem, csum = model.post.memory(ctx, codes)
        lq1 = model.post.logits1(mem, csum).float()
        z1 = HL.gumbel_draw(lq1)
        oh1 = F.one_hot(z1, HM.C1).float()
        lq2 = model.post.logits2(mem, csum, oh1.to(mem.dtype)).float()
        z2 = HL.gumbel_draw(lq2)
        oh2 = F.one_hot(z2, HM.C2).float()
    zs = zstar(model, ctx, codes)
    N = HL.N
    vid = torch.zeros(B, dtype=torch.bool, device=dev)
    for r in VIDEO_ROLES:
        vid |= is_[r]
    con = torch.zeros(B, dtype=torch.bool, device=dev)
    for r in PLAN_ROLES:
        con |= is_[r]
    assert not (vid & con).any() and bool((vid | con | is_["V"]).all())
    v_mask = HL.ardm_mask(B, N, dev)
    v_mask = torch.where(is_["RH"][:, None], torch.ones_like(v_mask), v_mask)
    z1_hid = torch.zeros(B, K1, dtype=torch.bool, device=dev)
    z2_hid = torch.zeros(B, HM.K2, dtype=torch.bool, device=dev)
    for r, (v1, v2) in HL.VIS.items():
        z1_hid |= is_[r][:, None] & (not v1)
        z2_hid |= is_[r][:, None] & (not v2)
    v_in = Mo.corrupt(codes, v_mask, HL.CORRUPT)
    ci = torch.nonzero(con).flatten()
    hid = rm_masks(len(ci), dev)
    vi = torch.nonzero(vid).flatten()
    # ---- graph-dependent part
    g, pen = model.gates(ctx[ci], mode, train=model.training)
    plan_rows = rm_rows_ce(model, ctx[ci], zs[ci], hid, g)
    term_plan = plan_rows.mean()
    e1, e2 = model.embed_z(0, oh1[vi]), model.embed_z(1, oh2[vi])
    lv, _, _ = model.forward_hrc(ctx[vi], v_in[vi], v_mask[vi], e1, z1_hid[vi], e2, z2_hid[vi])
    ce_v = F.cross_entropy(lv.float().reshape(-1, Mo.VOCAB), codes[vi].reshape(-1), reduction="none").view(len(vi), N)
    vm = v_mask[vi].float()
    rec = N * (ce_v * vm).sum(1) / vm.sum(1).clamp_min(1)
    terms = {}
    for r in VIDEO_ROLES:
        sel = is_[r][vi]
        terms[r] = rec[sel].mean() if sel.any() else rec.sum() * 0
    video = sum(HL.WEIGHTS[r] * terms[r] for r in VIDEO_ROLES if shares.get(r, 0.0) > 0)
    loss = (video + w_plan * term_plan) / N
    st = dict(plan_rm=term_plan.item(), rec_R=terms["R"].item() / N, rec_RH=terms["RH"].item() / N,
              sample_argmax_agree=float((torch.cat([z1, z2], 1) == zs).float().mean()))
    offd = OFF.to(dev)
    if mode == "learned":
        rho_hat = pen.mean() / float(offd.sum())
        dens_s = float((g[:, offd] > 0).float().mean())
        if adapt is not None:
            loss = loss + adapt.term(rho_hat)
        st.update(rho_expected=rho_hat.item(), density_sampled=dens_s, mu=adapt.mu if adapt is not None else None)
    else:
        st["density"] = float((g[:, offd] > 0).float().mean())
    if return_parts:
        return loss, st, dict(terms=terms, term_plan=term_plan, plan_rows=plan_rows, hid=hid, ci=ci, vi=vi, zs=zs, role=role,
                              g=g, pen=pen, z1=z1, z2=z2)
    return loss, st


# ------------------------------------------------------------------------------------------------ estimator
@torch.no_grad()
def rmce_gates(m, ctx, zs, masks, g):
    """S1's RM-CE per context and per mask under per-row gates g (B, S, S). masks (B, n_masks, S). -> (B, n_masks)"""
    out = torch.zeros(ctx.shape[0], masks.shape[1], device=ctx.device)
    for k in range(masks.shape[1]):
        hid = masks[:, k].to(ctx.device)
        ce = -SD.plan_lp(m, ctx, zs, hid, g).gather(-1, zs[..., None])[..., 0]
        out[:, k] = S * (ce * hid).sum(1) / hid.sum(1)
    return out


def graph_rows(G, B, device):
    g = torch.as_tensor(G).to(device).float().expand(B, S, S).clone()
    g[:, ~OFF.to(device)] = 1.0
    return g


def retention(rm_x, rm_dense, rm_empty):
    span = float(np.mean(rm_empty) - np.mean(rm_dense))
    return None if abs(span) < 1e-9 else float((np.mean(rm_empty) - np.mean(rm_x)) / span)
