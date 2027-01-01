"""SD-HRC: learned selective dependence and revision (PROPOSAL_HRC_SELECTIVE.md §3-§5). Implementation only; nothing
here launches GPU work. Approved for implementation and CPU tests by the user on 2026-12-31.

SDGen = HRCGen (unchanged video path) + a gate network over the 24 concept slots + a gated, relay-free, single-hop
PLAN forward:
  * plan rows (video entirely hidden, concept targets: roles A, B, P, V and the new leave-few-out role L) run
    forward_plan on [context 320 | concepts 24] plus 24 constant VALUE tokens (the slots' layer-0 inputs):
        context queries  -> context keys only                     (no relay through the context)
        concept query j  -> context keys, its own token, value token of slot i with additive bias log g_ij (i != j)
    the 340 video positions are not in the sequence at all (they are fully hidden in plan rows and, in E2, could
    relay information between concepts). Concept j therefore depends on slot i ONLY through the open edge i -> j:
    G is exactly the direct dependency graph (test sd_closed_edge_no_leak_cpu);
  * video rows (R, R1, R2, R0, RH: video targets) use HRCGen.forward_hrc unchanged (dense);
  * slot index s in 0..23: z1 slots 0..7, z2 slots 8..23 (C1 = C2 = 256).
Gate modes: "dense" (every edge open), "learned" (hard-concrete gates g_ij(c), L0 price lam per edge per context),
"fixed" (a given binary (24, 24) graph: the random matched-density control Rm, or a template).
Inference: sd_generate (dependency-aware schedule), loo_conditionals (graph colouring: chi(G) passes), sd_revise
(commit-time invalidation Delta, regret r, selective regeneration of graph children, tabu, halting)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import hrc_common as H  # noqa: F401
import models as Mo
import hrc_model as HM
import hrc_loss as HL
import hrc_sample as HS
import s3sampler as SS

S = HM.K1 + HM.K2                       # 24 slots
CZ = HM.C1
assert HM.C1 == HM.C2
BETA, GAMMA, ZETA = 2 / 3, -0.1, 1.1   # hard-concrete (Louizos et al. 2018)
LAM = 0.02                              # nats per edge per context (preregistered in the proposal)
N_L, W_L = 4, 1.0                       # leave-few-out rows per step; weight of their summed CE
B0 = 3.0                                # gate-logit initialization (P(open) ~ 0.99; eval gates all open)
TAG_SD, TAG_RV = 840, 841
MODES = ("dense", "learned", "fixed")
# S1 compute protection (PROTOCOL_HRC.md §14.6): a GPU job may start only if ledger + its estimate <= the limit
S1_LEDGER_LIMIT_H = 10.05       # ledger 7.85 h at preregistration + the S1 allowance of 2.2 union GPU-h
S1_EST_H = dict(train_pair=0.55, lik_DL=0.07, lik_R=0.04, struct=0.05, gen=0.15)   # union h, both seeds concurrent


def s1_budget_check(total_h, est_h, limit_h=S1_LEDGER_LIMIT_H):
    """-> (ok, message). ok iff the current ledger plus the job's estimate stays within the S1 limit."""
    ok = float(total_h) + float(est_h) <= float(limit_h) + 1e-9
    return ok, f"ledger {float(total_h):.3f} h + estimate {float(est_h):.3f} h {'<=' if ok else '>'} S1 limit {float(limit_h):.2f} h"


class PlanCalls:
    def __init__(self):
        self.plan = 0


CALLS = PlanCalls()


# ------------------------------------------------------------------------------------------------ gates
def hc_sample(alpha):
    u = torch.rand_like(alpha, dtype=torch.float32).clamp_(1e-6, 1 - 1e-6)
    s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + alpha.float()) / BETA)
    return (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)


def hc_eval(alpha):
    """binary evaluation gates: 1[test-time hard-concrete estimate > 1/2]."""
    return ((torch.sigmoid(alpha.float()) * (ZETA - GAMMA) + GAMMA).clamp(0, 1) > 0.5).float()


def hc_p_open(alpha):
    return torch.sigmoid(alpha.float() - BETA * math.log(-GAMMA / ZETA))


OFFDIAG = ~torch.eye(S, dtype=torch.bool)


class GateNet(nn.Module):
    """alpha_ij(c) = w . tanh(W_c hbar_c + e_i^src + e_j^dst) + b_ij (i = source, j = target)."""
    def __init__(self, D, d=64, b0=B0):
        super().__init__()
        self.Wc = nn.Linear(D, d)
        self.src = nn.Parameter(torch.randn(S, d) * 0.02)
        self.dst = nn.Parameter(torch.randn(S, d) * 0.02)
        self.w = nn.Parameter(torch.zeros(d))
        self.b = nn.Parameter(torch.full((S, S), float(b0)))

    def forward(self, hbar):
        t = torch.tanh(self.Wc(hbar.float())[:, None, None, :] + self.src[None, :, None, :] + self.dst[None, None, :, :])
        return t @ self.w + self.b                                              # (B, S, S)


def random_graph(density, seed):
    """fixed binary (S, S) graph with round(density * S * (S - 1)) off-diagonal edges, uniformly chosen."""
    g = torch.Generator().manual_seed(int(seed))
    n = int(round(float(density) * S * (S - 1)))
    idx = torch.nonzero(OFFDIAG).tolist()
    pick = torch.randperm(len(idx), generator=g)[:n]
    G = torch.zeros(S, S)
    for t in pick.tolist():
        G[idx[t][0], idx[t][1]] = 1.0
    return G


# ------------------------------------------------------------------------------------------------ model
class SDGen(HM.HRCGen):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.gate = GateNet(self.D)
        self.register_buffer("fixed_graph", torch.zeros(S, S))

    def ctx_summary(self, ctx):
        B = ctx.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, HM.N_CTX, -1)
        x_ctx = self.ctx_proj(c) + self.pos(self.ctx_coords) + self.ctx_type
        return x_ctx, x_ctx.mean(1).detach()

    def gates(self, ctx, mode, train):
        """-> g (B, S, S) in [0, 1] (diagonal 1, unused), penalty (B,) = expected number of open off-diagonal edges."""
        B = ctx.shape[0]
        if mode == "dense":
            return torch.ones(B, S, S, device=ctx.device), torch.zeros(B, device=ctx.device)
        if mode == "fixed":
            g = self.fixed_graph.to(ctx.device).expand(B, S, S).clone()
            g[:, ~OFFDIAG.to(ctx.device)] = 1.0
            return g, torch.zeros(B, device=ctx.device)
        assert mode == "learned", mode
        _, hbar = self.ctx_summary(ctx)
        alpha = self.gate(hbar)
        g = hc_sample(alpha) if train else hc_eval(alpha)
        g = torch.where(OFFDIAG.to(ctx.device), g, torch.ones_like(g))
        pen = (hc_p_open(alpha) * OFFDIAG.to(ctx.device)).sum((1, 2))
        return g, pen

    def forward_plan(self, ctx, z1_in, z1_hid, z2_in, z2_hid, g):
        """gated single-hop relay-free plan forward. g (B, S, S): g[b, i, j] = gate of edge i -> j.
        -> z1 logits (B, K1, C1), z2 logits (B, K2, C2)."""
        B = ctx.shape[0]
        x_ctx, _ = self.ctx_summary(ctx)
        zs = []
        for lvl, (zin, hid) in enumerate(((z1_in, z1_hid), (z2_in, z2_hid))):
            m = self.z_emb[lvl][-1].to(zin.dtype).expand_as(zin)
            zs.append(torch.where(hid[..., None], m, zin) + self.z_pos[lvl] + self.z_type[lvl])
        z0 = torch.cat([zs[0].to(x_ctx.dtype), zs[1].to(x_ctx.dtype)], 1)        # (B, S, D)
        x = torch.cat([x_ctx, z0], 1)                                             # (B, 344, D)
        u = z0                                                                    # constant value tokens
        mask = plan_mask(g)                                                       # (B, 1, 344, 368) float32
        for b in self.tf.blocks:
            x = x + gated_attn(b, x, u, mask)
            x = x + b.mlp(b.ln2(x))
        h = self.tf.ln_f(x)
        CALLS.plan += 1
        return self.z_head[0](h[:, HM.N_CTX:HM.N_CTX + HM.K1]), self.z_head[1](h[:, HM.N_CTX + HM.K1:])


def plan_mask(g):
    """additive mask (B, 1, 344, 368) over keys [context 320 | concept tokens 24 | value tokens 24]."""
    B, dev = g.shape[0], g.device
    NQ, NK, NC = HM.N_CTX + S, HM.N_CTX + 2 * S, HM.N_CTX
    ninf = float("-inf")
    m = torch.full((B, NQ, NK), ninf, device=dev)
    m[:, :, :NC] = 0.0                                                            # every query reads the context
    ar = torch.arange(S, device=dev)
    m[:, NC + ar, NC + ar] = 0.0                                                  # concept j: its own token
    gb = g.float().transpose(1, 2)                                               # (B, j, i)
    bias = torch.where(gb > 0, torch.log(gb.clamp_min(1e-30)), torch.full_like(gb, ninf))
    bias[:, ar, ar] = ninf                                                        # own value token: via own token only
    m[:, NC:, NC + S:] = bias
    return m[:, None]


def gated_attn(b, x, u, mask):
    """the block's attention with extra constant key/value tokens u; explicit softmax (the mask carries gradients)."""
    A = b.attn
    B, Nx, D = x.shape
    q, k, v = A.qkv(b.ln1(x)).view(B, Nx, 3, A.nh, A.hd).permute(2, 0, 3, 1, 4)
    _, ku, vu = A.qkv(b.ln1(u)).view(B, S, 3, A.nh, A.hd).permute(2, 0, 3, 1, 4)
    q, k, ku = A.qn(q), A.kn(k), A.kn(ku)
    K = torch.cat([k, ku], 2); V = torch.cat([v, vu], 2)
    att = (q.float() @ K.float().transpose(-1, -2)) / math.sqrt(A.hd) + mask
    o = (torch.softmax(att, -1) @ V.float()).to(x.dtype)
    return A.proj(o.transpose(1, 2).reshape(B, Nx, D))


def load_from_hrc(model, state):
    """load an HRCGen state dict into an SDGen; only the gate network and the fixed-graph buffer may be missing."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith("gate.") or k == "fixed_graph" for k in missing), missing
    return missing


# ------------------------------------------------------------------------------------------------ training loss
def sd_step_loss(model, ctx, codes, mode="learned", lam=LAM, n_L=N_L, w_L=W_L, compute=None, shares=None,
                 return_parts=False, tau=None, legacy=False):
    """HL.step_loss with (i) video rows through the dense forward_hrc and plan rows (A, B, P, V) plus n_L leave-few-out
    rows through the gated forward_plan, (ii) the L-role CE and the L0 price lam per edge. legacy=True, n_L=0: the
    exact HL.step_loss computation (test sd_legacy_equivalence_cpu). Every random draw of HL.step_loss happens first,
    in the same order; SD's own draws (L subsets, hard-concrete noise) come after."""
    B, dev = codes.shape[0], codes.device
    role = HL.assign_roles(B, dev, shares)
    is_ = {r: role == i for i, r in enumerate(HL.ROLES)}
    mem, csum = model.post.memory(ctx, codes)
    lq1 = model.post.logits1(mem, csum).float()
    logq1 = F.log_softmax(lq1, -1); q1 = logq1.exp()
    if tau is None:
        z1 = HL.gumbel_draw(lq1)
        z1_st = HL.st_rows(q1, z1, HM.C1)
    else:
        z1_st, z1 = HL.relaxed_rows(lq1, tau)
    lq2 = model.post.logits2(mem, csum, z1_st).float()
    logq2 = F.log_softmax(lq2, -1); q2 = logq2.exp()
    if tau is None:
        z2 = HL.gumbel_draw(lq2)
        z2_st = HL.st_rows(q2, z2, HM.C2)
    else:
        z2_st, z2 = HL.relaxed_rows(lq2, tau)
    N = HL.N
    v_mask = HL.ardm_mask(B, N, dev)
    rec_rows = is_["R"] | is_["R1"] | is_["R2"] | is_["R0"] | is_["RH"]
    plan_rows = is_["A"] | is_["B"] | is_["P"] | is_["RH"]
    v_mask = torch.where(plan_rows[:, None], torch.ones_like(v_mask), v_mask)
    tv = torch.rand(B, device=dev)
    v_mask = torch.where(is_["V"][:, None], torch.rand(B, N, device=dev) < tv[:, None], v_mask)
    lvl2 = torch.rand(B, device=dev) < 0.5
    m1 = HL.ardm_mask(B, HM.K1, dev); m2 = HL.ardm_mask(B, HM.K2, dev)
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
    det1 = (is_["B"] | is_["P"] | is_["V"])[:, None, None]
    det2 = (is_["P"] | is_["V"])[:, None, None]
    z1_rows = torch.where(det1, z1_st.detach(), z1_st)
    z2_rows = torch.where(det2, z2_st.detach(), z2_st)
    v_in = Mo.corrupt(codes, v_mask, HL.CORRUPT)
    v_in = torch.where(rec_rows[:, None], v_in, codes)
    e1, e2 = model.embed_z(0, z1_rows), model.embed_z(1, z2_rows)
    pen = None
    if legacy:
        lv, l1, l2 = model.forward_hrc(ctx, v_in, v_mask, e1, z1_hid, e2, z2_hid)
    else:
        vid = torch.nonzero(rec_rows).flatten()
        con = torch.nonzero(is_["A"] | is_["B"] | is_["P"] | is_["V"]).flatten()
        # leave-few-out rows: the first n_L videos again, every slot visible except |H| ~ U{1,2,3} slots of either level
        nl = min(n_L, B)
        sizes = torch.randint(1, 4, (nl,), device=dev)
        Hm = torch.rand(nl, S, device=dev).argsort(1).argsort(1) < sizes[:, None]
        li = torch.arange(nl, device=dev)
        cc = torch.cat([con, li])
        assert len(cc) > 0, "no plan rows and no leave-few-out rows"
        g, pen_rows = model.gates(ctx[cc], mode, train=model.training)
        h1 = torch.cat([z1_hid[con], Hm[:, :HM.K1]]); h2 = torch.cat([z2_hid[con], Hm[:, HM.K1:]])
        f1 = torch.cat([e1[con], model.embed_z(0, z1_st[li].detach())])
        f2 = torch.cat([e2[con], model.embed_z(1, z2_st[li].detach())])
        p1, p2 = model.forward_plan(ctx[cc], f1, h1, f2, h2, g)
        if len(vid):
            lv_v, _, _ = model.forward_hrc(ctx[vid], v_in[vid], v_mask[vid], e1[vid], z1_hid[vid], e2[vid], z2_hid[vid])
            lv = lv_v.new_zeros(B, N, Mo.VOCAB).index_copy(0, vid, lv_v)
        else:
            lv = p1.new_zeros(B, N, Mo.VOCAB)
        l1 = p1.new_zeros(B, HM.K1, HM.C1).index_copy(0, con, p1[:len(con)])
        l2 = p2.new_zeros(B, HM.K2, HM.C2).index_copy(0, con, p2[:len(con)])
        lpL = F.log_softmax(torch.cat([p1[len(con):], p2[len(con):]], 1).float(), -1)     # (nl, S, C)
        qL = torch.cat([q1[li], q2[li]], 1).detach()
        ceL = -(qL * lpL).sum(-1)                                                          # (nl, S)
        termL = (ceL * Hm.float()).sum(1).mean() if nl else lpL.sum() * 0
        pen = pen_rows.mean()
    if compute is not None:
        compute["units"] = compute.get("units", 0.0) + 3.0
    ce_v = F.cross_entropy(lv.float().reshape(-1, Mo.VOCAB), codes.reshape(-1), reduction="none").view(B, N)
    vm = v_mask.float()
    rec = N * (ce_v * vm).sum(1) / vm.sum(1).clamp_min(1)
    logp1 = F.log_softmax(l1.float(), -1); logp2 = F.log_softmax(l2.float(), -1)
    kl1_e = HL.cat_kl(q1, logq1, logp1.detach())
    kl1_m = HL.cat_kl(q1.detach(), logq1.detach(), logp1)
    kl2_e = HL.cat_kl(q2, logq2, logp2.detach())
    kl2_m = HL.cat_kl(q2.detach(), logq2.detach(), logp2)

    def rate_term(sel, kl_e, kl_m):
        if not sel.any():
            return kl_e.sum() * 0, kl_e.new_zeros(kl_e.shape[1])
        per_slot = kl_e[sel].mean(0)
        fb = torch.clamp(per_slot, min=HL.LAMBDA).sum()
        return fb + kl_m[sel].sum(1).mean(), per_slot.detach()
    t_a, ps1 = rate_term(is_["A"], kl1_e, kl1_m)
    t_b, ps2 = rate_term(is_["B"], kl2_e, kl2_m)
    ce1 = -(q1.detach() * logp1).sum(-1)
    ce2 = -(q2.detach() * logp2).sum(-1)

    def masked_mean(ce, hid, sel, K):
        h = hid.float() * sel.float()[:, None]
        return (K * (ce * h).sum(1) / h.sum(1).clamp_min(1))
    p_row = torch.where(lvl2, masked_mean(ce2, z2_hid, is_["P"], HM.K2), masked_mean(ce1, z1_hid, is_["P"], HM.K1))
    v_row = masked_mean(ce1, z1_hid, is_["V"], HM.K1)

    def mean_of(x, sel):
        return x[sel].mean() if sel.any() else x.sum() * 0
    terms = dict(R=mean_of(rec, is_["R"]), R1=mean_of(rec, is_["R1"]), R2=mean_of(rec, is_["R2"]), R0=mean_of(rec, is_["R0"]),
                 RH=mean_of(rec, is_["RH"]), A=t_a, B=t_b, P=mean_of(p_row, is_["P"]), V=mean_of(v_row, is_["V"]))
    loss = sum(HL.WEIGHTS[r] * terms[r] for r in HL.ROLES if (shares or HL.SHARES).get(r, 0.0) > 0) / N
    st = {}
    if not legacy:
        loss = loss + (w_L * termL + lam * pen) / N
        terms["L"], terms["pen"] = termL, pen
        st.update(L=termL.item(), pen_edges=pen.item(), density_sampled=float((g[:, OFFDIAG.to(g.device)] > 0).float().mean()))
    with torch.no_grad():
        st.update(rec_R=terms["R"].item() / N, rec_RH=terms["RH"].item() / N, prior_P=terms["P"].item(),
                  kl1=(q1 * (logq1 - logp1)).sum(-1)[is_["A"]].sum(1).mean().item() if is_["A"].any() else float("nan"),
                  kl2=(q2 * (logq2 - logp2)).sum(-1)[is_["B"]].sum(1).mean().item() if is_["B"].any() else float("nan"))
    if return_parts:
        return loss, st, dict(terms=terms, role=role, z1=z1, z2=z2, q1=q1, q2=q2)
    return loss, st


# ------------------------------------------------------------------------------------------------ inference
def plan_lp(model, ctx, z, hid, g):
    """log-probabilities (B, S, C) of every slot under the gated plan prior; z (B, S) long, hid (B, S) True = hidden."""
    with HS._ac(ctx.device):
        l1, l2 = model.forward_plan(ctx, model.embed_z(0, z[:, :HM.K1]), hid[:, :HM.K1],
                                    model.embed_z(1, z[:, HM.K1:]), hid[:, HM.K1:], g)
    return F.log_softmax(torch.cat([l1, l2], 1).float(), -1)


def undirected(g):
    a = (g > 0) | (g > 0).transpose(1, 2)
    return a & OFFDIAG.to(g.device)


def greedy_independent(conf, U, adj):
    """per row: slots of U in decreasing confidence, each added if it has no edge to a slot already chosen."""
    order = torch.where(U, conf, torch.full_like(conf, float("-inf"))).argsort(1, descending=True)
    sel = torch.zeros_like(U)
    ar = torch.arange(U.shape[0], device=U.device)
    for k in range(S):
        s = order[:, k]
        ok = U[ar, s] & ~(adj[ar, s] & sel).any(1)
        sel[ar, s] = sel[ar, s] | ok
    return sel


def colouring(adj):
    """greedy colouring per row in slot order: (B, S) colours, no edge inside a colour class."""
    B = adj.shape[0]
    col = torch.full((B, S), -1, dtype=torch.long, device=adj.device)
    ar = torch.arange(B, device=adj.device)
    for s in range(S):
        used = torch.zeros(B, S + 1, dtype=torch.bool, device=adj.device)
        nb = adj[:, s] & (col >= 0)
        used.scatter_(1, torch.where(nb, col, torch.full_like(col, S)), True)
        used[:, S] = False
        col[ar, s] = (~used[:, :S]).float().argmax(1)
    return col


@torch.no_grad()
def sd_generate(model, ctx, ids, seed, g, P_max=4, T=1.0, restrict=None, z_init=None, tag=TAG_SD):
    """dependency-aware plan generation. restrict (B, S) bool: the slots to (re)generate (others stay, visible).
    -> z (B, S), commit log-probs (B, S) (entries of generated slots), plan passes per row (B,)."""
    B, dev = ctx.shape[0], ctx.device
    z = torch.zeros(B, S, dtype=torch.long, device=dev) if z_init is None else z_init.clone()
    U = torch.ones(B, S, dtype=torch.bool, device=dev) if restrict is None else restrict.clone()
    commit = torch.zeros(B, S, device=dev)
    passes = torch.zeros(B, dtype=torch.long, device=dev)
    kd = SS.KeyDraw(ids, seed, dev)
    adj = undirected(g)
    for p in range(P_max):
        if not U.any():
            break
        lp = plan_lp(model, ctx, z, U, g)
        A = U.clone() if p == P_max - 1 else greedy_independent(lp.max(-1).values, U, adj)
        draw = kd.gumbel(lp, tag, p + 1, T=T)
        z = torch.where(A, draw, z)
        commit = torch.where(A, lp.gather(-1, draw[..., None])[..., 0], commit)
        passes += U.any(1).long()
        U = U & ~A
    return z, commit, passes


@torch.no_grad()
def loo_conditionals(model, ctx, z, g):
    """p(z_i | c, z_{-i}) for every slot, one gated pass per colour class. -> lp (B, S, C), passes per row (B,)."""
    col = colouring(undirected(g))
    lp = torch.zeros(z.shape[0], S, CZ, device=ctx.device)
    for c in range(int(col.max()) + 1):
        hid = col == c
        lp = torch.where(hid[..., None], plan_lp(model, ctx, z, hid, g), lp)
    return lp, col.max(1).values + 1


@torch.no_grad()
def sd_revise(model, ctx, ids, z, commit, g, seed, tau_d=math.log(2), tau_r=math.log(4), R_max=2, depth=1,
              apply=True, children="graph"):
    """commit-time invalidation and selective regeneration (PROPOSAL_HRC_SELECTIVE.md §5).
    children: "graph" (G's children of the revised slot), "all" (every other non-tabu slot), "random" (a keyed random
    set of the same size as the graph children). apply=False: detection only (z unchanged).
    -> z, commit, plan passes per row, record dict."""
    B, dev = z.shape[0], z.device
    z, commit = z.clone(), commit.clone()
    tabu = torch.zeros(B, S, dtype=torch.bool, device=dev)
    active = torch.ones(B, dtype=torch.bool, device=dev)
    passes = torch.zeros(B, dtype=torch.long, device=dev)
    ar = torch.arange(B, device=dev)
    rec = dict(revised=torch.zeros(B, S, dtype=torch.bool, device=dev), regenerated=torch.zeros(B, S, dtype=torch.bool, device=dev),
               flagged=torch.zeros(B, dtype=torch.long, device=dev), rounds=torch.zeros(B, dtype=torch.long, device=dev))
    for r in range(R_max):
        lp, npass = loo_conditionals(model, ctx, z, g)
        passes += npass * active.long()
        cur = lp.gather(-1, z[..., None])[..., 0]
        delta, reg = commit - cur, lp.max(-1).values - cur
        cand = (delta > tau_d) & (reg > tau_r) & ~tabu & active[:, None]
        rec["flagged"] += cand.sum(1)
        active = active & cand.any(1)
        if not apply or not active.any():
            break
        rec["rounds"] += active.long()
        i_star = torch.where(cand, reg, torch.full_like(reg, float("-inf"))).argmax(1)
        new = lp[ar, i_star].argmax(-1)
        z[ar[active], i_star[active]] = new[active]
        commit[ar[active], i_star[active]] = lp[ar, i_star, new][active]
        tabu[ar[active], i_star[active]] = True
        rec["revised"][ar[active], i_star[active]] = True
        frontier = (g[ar, i_star] > 0) & OFFDIAG.to(dev)[i_star] & ~tabu & active[:, None]
        if children == "all":
            frontier = ~tabu & active[:, None]
        elif children == "random":
            n = frontier.sum(1)
            u = SS.keyed(ids, seed, r, 0, TAG_RV, (S,), dev)
            u = torch.where(tabu, torch.full_like(u, 2.0), u)
            frontier = (u.argsort(1).argsort(1) < n[:, None]) & ~tabu & active[:, None]
        done = tabu.clone()
        for d in range(depth):
            if not frontier.any():
                break
            old = z.clone()
            zz, cc, pp = sd_generate(model, ctx, ids, seed + 1000 * r + d, g, P_max=2, restrict=frontier, z_init=z, tag=TAG_RV)
            z = torch.where(frontier, zz, z); commit = torch.where(frontier, cc, commit); passes += pp
            rec["regenerated"] |= frontier
            done |= frontier
            changed = frontier & (z != old)
            frontier = (changed[:, :, None] & (g > 0)).any(1) & ~done
    return z, commit, passes, rec


# ------------------------------------------------------------------------------------------------ evaluation statistics
@torch.no_grad()
def sd_plan_stats(model, ctx, codes, mode, seed=61_001, n_masks=2):
    """plan prior statistics on posterior-argmax codes z*: random-mask plan conditional cross-entropy (RM-CE) over the 24 slots (nats per context), the
    rates KL1 (z1 | c) and KL2 (z2 | c, z1*), the leave-one-out CE, binary gate density and context variability."""
    was = model.training
    model.eval()
    B, dev = ctx.shape[0], ctx.device
    with torch.autocast("cuda", enabled=False):
        lq1, lq2, z1 = model.posterior_logits(ctx.float(), codes)
    z = torch.cat([z1, lq2.argmax(-1)], 1)
    q = torch.cat([F.softmax(lq1.float(), -1), F.softmax(lq2.float(), -1)], 1)
    g, _ = model.gates(ctx, mode, train=False)
    gen = torch.Generator().manual_seed(seed)
    nll = 0.0
    for _ in range(n_masks):
        k = torch.randint(1, S + 1, (B,), generator=gen)
        hid = (torch.rand(B, S, generator=gen).argsort(1).argsort(1) < k[:, None]).to(dev)
        lp = plan_lp(model, ctx, z, hid, g)
        ce = -lp.gather(-1, z[..., None])[..., 0]
        nll = nll + S * (ce * hid).sum(1) / hid.sum(1)
    nll = nll / n_masks
    T1 = torch.zeros(B, S, dtype=torch.bool, device=dev); T1[:, :HM.K1] = True
    lpa = plan_lp(model, ctx, z, torch.ones(B, S, dtype=torch.bool, device=dev), g)
    lpb = plan_lp(model, ctx, z, ~T1, g)
    lq = torch.log(q.clamp_min(1e-30))
    kl1 = (q[:, :HM.K1] * (lq[:, :HM.K1] - lpa[:, :HM.K1])).sum((-1, -2))
    kl2 = (q[:, HM.K1:] * (lq[:, HM.K1:] - lpb[:, HM.K1:])).sum((-1, -2))
    lpl, npass = loo_conditionals(model, ctx, z, g)
    loo = -lpl.gather(-1, z[..., None])[..., 0].mean(1)
    off = OFFDIAG.to(dev)
    dens = g[:, off].mean(1)
    out = dict(plan_rmce=float(nll.mean()), kl1=float(kl1.mean()), kl2=float(kl2.mean()), loo_ce_per_slot=float(loo.mean()),
               density=float(dens.mean()), density_std_over_contexts=float(dens.std()) if B > 1 else 0.0,
               colour_passes=float(npass.float().mean()))
    if mode == "learned":
        _, hbar = model.ctx_summary(ctx)
        po = hc_p_open(model.gate(hbar))[:, off]
        out["p_open_mean"] = float(po.mean())
        out["p_open_std_over_contexts_mean"] = float(po.std(0).mean()) if B > 1 else 0.0
    model.train(was)
    return out
