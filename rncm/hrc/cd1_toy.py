"""CD1: CPU toy for context-dependent selective dependencies (CONTEXT_DEPENDENT_EXPERIMENT_MATRIX.md §1, §5.3, §5.4).
CPU only. One process per (toy, seed):  python cd1_toy.py --toy pos|null --seed 40|41
-> runs/hrc/cd1/<toy>_s<seed>/<arm>.pt (model) and results/hrc/cd_design/cd1_<toy>_s<seed>.json

World (§5.4): 12 slots x 8 values; c ~ N(0, I_8); regime r = argmax(c_1..c_4); each regime has a partition of the
slots into 4 groups of 3 (pos: one per regime; null: one shared); a group shares g ~ pi_r; slot value
z = (g + delta_slot) mod 8 with probability 0.85, else uniform. True graph of r: i -> j iff same group (24 edges).

Model: the gated single-hop plan forward in small (4 context tokens, 12 concept queries, constant value tokens,
2 layers, D 64, 4 heads). Query j reads the context tokens, its own token and value token u_i with multiplicative
gate g_ij (= the real log-g bias for binary g; keeps a gradient at g = 0). Gates: exactly k open edges per context
(top-k), straight-through with a sigmoid surrogate; scores s_ij = (W_q h_j).(W_k h_i)/sqrt(d) + b_ij."""
import argparse, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(int(os.environ.get("RNCM_THREADS", "3")))
S, V, R, NG, NCTX, CD = 12, 8, 4, 4, 4, 8
P_TIE = 0.85
WORLD_SEED = 86_000
K_TRUE = 24
STEPS, BATCH, LR = 2000, 256, 2e-3
N_EVAL, N_MASK = 2048, 8
OFF = ~torch.eye(S, dtype=torch.bool)
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "runs", "hrc", "cd1")
RES = os.path.join(os.path.dirname(HERE), "results", "hrc", "cd_design")


# ------------------------------------------------------------------------------------------------ world
class World:
    def __init__(self, toy):
        rng = np.random.default_rng(WORLD_SEED)
        parts = np.stack([rng.permutation(S).reshape(NG, 3) for _ in range(R)])
        self.pi = rng.dirichlet(np.ones(V), size=R)                    # (R, V) regime-specific value distribution
        self.delta = rng.integers(0, V, S)                             # fixed per slot
        if toy == "null":
            parts = np.repeat(parts[:1], R, 0)
        self.group = np.zeros((R, S), int)
        for r in range(R):
            for gi, mem in enumerate(parts[r]):
                self.group[r, mem] = gi
        T = (self.group[:, :, None] == self.group[:, None, :]) & ~np.eye(S, dtype=bool)[None]
        self.true = torch.as_tensor(T, dtype=torch.float32)            # (R, S, S), [r, i (source), j (target)]
        self.union_edges = int(T.any(0).sum())

    def sample(self, rng, n):
        c = rng.standard_normal((n, CD)).astype(np.float32)
        r = c[:, :R].argmax(1)
        cum = self.pi[r].cumsum(1)
        g = (rng.random((n, NG, 1)) > cum[:, None, :]).sum(-1).clip(0, V - 1)          # (n, NG) ~ pi_r
        grp = self.group[r]                                                             # (n, S)
        z = (np.take_along_axis(g, grp, 1) + self.delta[None]) % V
        noise = rng.random((n, S)) > P_TIE
        z = np.where(noise, rng.integers(0, V, (n, S)), z)
        return torch.from_numpy(c), torch.from_numpy(r), torch.from_numpy(z).long()


def rm_masks(rng, n, m=1):
    """(n, m, S) bool: |H| ~ U{1..S}, H uniform of that size."""
    k = rng.integers(1, S + 1, (n, m))
    rk = rng.random((n, m, S)).argsort(-1).argsort(-1)
    return torch.from_numpy(rk < k[..., None])


# ------------------------------------------------------------------------------------------------ model
class Block(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        self.H = H
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q, self.k, self.v, self.o = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def attn(self, x, u, M):
        """x (B, Q, D) queries [context | concepts]; keys [x | u]; M (B, Q, Q + S) multiplicative weights in [0, 1]."""
        B, Q, D = x.shape
        h = self.ln1(torch.cat([x, u], 1))
        q = self.q(h[:, :Q]).view(B, Q, self.H, -1).transpose(1, 2)
        k = self.k(h).view(B, Q + S, self.H, -1).transpose(1, 2)
        v = self.v(h).view(B, Q + S, self.H, -1).transpose(1, 2)
        sc = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        Mb = M[:, None]
        mx = sc.masked_fill(Mb <= 0, float("-inf")).amax(-1, keepdim=True).detach()   # max over OPEN keys only
        w = (sc - mx).clamp(max=30.0).exp() * Mb          # closed keys: exactly 0 in the forward; gradient to M kept
        a = w / w.sum(-1, keepdim=True)                   # >= 1 (the open max key); no eps
        return self.o((a @ v).transpose(1, 2).reshape(B, Q, D))

    def forward(self, x, u, M):
        x = x + self.attn(x, u, M)
        return x + self.mlp(self.ln2(x))


class Toy(nn.Module):
    def __init__(self, arm, n_extra=0, D=64, H=4, L=2, dg=32):
        super().__init__()
        self.arm, self.D, self.n_extra = arm, D, n_extra
        self.ctx_proj = nn.Linear(CD, NCTX * D)
        self.ctx_pos = nn.Parameter(torch.randn(NCTX + n_extra, D) * 0.02)
        self.z_emb = nn.Embedding(V + 1, D)                 # index V = [MASK]
        self.z_pos = nn.Parameter(torch.randn(S, D) * 0.02)
        self.blocks = nn.ModuleList([Block(D, H) for _ in range(L)])
        self.ln_f = nn.LayerNorm(D)
        self.head = nn.Linear(D, V)
        self.Wq, self.Wk = nn.Linear(D, dg), nn.Linear(D, dg)
        self.gb = nn.Parameter(torch.zeros(S, S))
        self.h_const = nn.Parameter(torch.randn(S, D) * 0.02)
        self.pp_proj = nn.Linear(D, D) if n_extra else None

    def mask_matrix(self, g, B):
        """g (B, S, S) [i source, j target] in [0, 1] -> (B, Q, Q + S), Q = NCTX + extra + S."""
        NC = NCTX + self.n_extra
        Q = NC + S
        M = torch.zeros(B, Q, Q + S)
        M[:, :, :NC] = 1.0                                     # everybody reads the context
        ar = torch.arange(S)
        M[:, NC + ar, NC + ar] = 1.0                           # concept j: its own token
        M[:, NC:, Q:] = g.transpose(1, 2) * OFF.float()        # concept j reads value token i with g_ij; own value: never
        return M

    def plan(self, c, z, hid, g, extra=None, return_h=False):
        B = len(c)
        x_ctx = self.ctx_proj(c).view(B, NCTX, self.D)
        if extra is not None:
            x_ctx = torch.cat([x_ctx, self.pp_proj(extra)], 1)
        x_ctx = x_ctx + self.ctx_pos
        tok = self.z_emb(torch.where(hid, torch.full_like(z, V), z)) + self.z_pos
        x = torch.cat([x_ctx, tok], 1)
        u = tok                                                # constant value tokens (same hidden set as own)
        M = self.mask_matrix(g, B)
        for b in self.blocks:
            x = b(x, u, M)
        h = self.ln_f(x[:, -S:])
        return h if return_h else self.head(h)

    def prepass(self, c):
        B = len(c)
        z = torch.zeros(B, S, dtype=torch.long)
        hid = torch.ones(B, S, dtype=torch.bool)
        extra = torch.zeros(B, S, self.D) if self.n_extra else None
        return self.plan(c, z, hid, torch.zeros(B, S, S), extra=extra, return_h=True)

    def scores(self, h):
        """h (B, S, D) -> s (B, S, S) [i source, j target]."""
        q, k = self.Wq(h), self.Wk(h)
        return (k @ q.transpose(1, 2)) / math.sqrt(q.shape[-1]) + self.gb


def topk_st(s, k):
    """exactly k open off-diagonal edges per row; straight-through sigmoid surrogate."""
    B = len(s)
    sm = s.masked_fill(~OFF, float("-inf")).flatten(1)
    hard = torch.zeros_like(sm).scatter_(1, sm.topk(k, -1).indices, 1.0).view(B, S, S)
    soft = torch.sigmoid(s) * OFF
    return hard + (soft - soft.detach())                  # forward value exactly the binary top-k graph


def hard_topk(score, k):
    """score (B, S, S) no grad -> binary top-k graphs."""
    sm = score.masked_fill(~OFF, float("-inf")).flatten(1)
    return torch.zeros_like(sm).scatter_(1, sm.topk(k, -1).indices, 1.0).view_as(score)


# ------------------------------------------------------------------------------------------------ arms
class Arm:
    """gate rule of one arm: (model, c, r, hid, train) -> (g, extra, scores or None)."""

    def __init__(self, name, k, world, helpers=None):
        self.name, self.k, self.world, self.h = name, k, world, helpers or {}
        base = name.split("_")[0]
        self.base = base
        if base.startswith("RAND"):
            gen = torch.Generator().manual_seed(86_100 + int(base[4:]))
            idx = torch.nonzero(OFF.flatten()).flatten()
            G = torch.zeros(S * S); G[idx[torch.randperm(len(idx), generator=gen)[:k]]] = 1.0
            self.fixed = G.view(S, S)

    def __call__(self, m, c, r, hid, perm=None):
        B, b, k = len(c), self.base, self.k
        if b == "DENSE":
            return OFF.float().expand(B, S, S), None, None
        if b == "EMPTY":
            return torch.zeros(B, S, S), None, None
        if b == "ORACLE":
            return self.world.true[r], None, None
        if b.startswith("RAND"):
            return self.fixed.expand(B, S, S), None, None
        if b in ("LCI", "LCIPP"):
            s = m.scores(m.h_const.expand(B, S, m.D))
            extra = m.prepass(c) if b == "LCIPP" else None
            return topk_st(s, k), extra, s
        if b == "LCD":
            s = m.scores(m.prepass(c))
            return topk_st(s, k), None, s
        if b == "LCDSHUF":
            p = perm if perm is not None else derange(B)
            s = m.scores(m.prepass(c[p]))
            return topk_st(s, k), None, s
        if b == "CNT":                                          # LCD's per-context counts, LCD's mean scores as ranking
            with torch.no_grad():
                lcd = self.h["LCD"]
                cnt = hard_topk(lcd.scores(lcd.prepass(c)), k).sum(1)              # (B, S) open sources per target
                order = self.h["LCD_rank"].masked_fill(~OFF, float("-inf")).argsort(0, descending=True)   # (S, S): per target j
                rank_pos = torch.empty_like(order); rank_pos.scatter_(0, order, torch.arange(S)[:, None].expand(S, S))
                g = (rank_pos[None] < cnt[:, None, :]).float() * OFF
            return g, None, None
        if b == "VIS":                                          # LCI's ranking, top-k among visible sources
            with torch.no_grad():
                sc = self.h["LCI_rank"].masked_fill(~OFF, float("-inf")).expand(B, S, S)
                sc = sc.masked_fill(hid[:, :, None], float("-inf")).flatten(1)
                nvis = torch.isfinite(sc).sum(1)
                top = sc.argsort(-1, descending=True)
                keep = torch.arange(S * S)[None] < torch.minimum(nvis, torch.tensor(k))[:, None]
                g = torch.zeros(B, S * S).scatter_(1, top, keep.float()).view(B, S, S)
            return g, None, None
        raise KeyError(b)


def derange(n, gen=None):
    while True:
        p = torch.randperm(n, generator=gen)
        if (p != torch.arange(n)).all():
            return p


def rmce(logits, z, hid):
    ce = F.cross_entropy(logits.flatten(0, 1), z.flatten(), reduction="none").view_as(z)
    return S * (ce * hid).sum(1) / hid.sum(1)


def train(arm, world, seed, toy):
    torch.manual_seed(seed)
    m = Toy(arm.name, n_extra=S if arm.base == "LCIPP" else 0)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    rng = np.random.default_rng(1000 * seed + (0 if toy == "pos" else 1))          # same data stream for every arm
    t = time.time()
    for step in range(STEPS):
        c, r, z = world.sample(rng, BATCH)
        hid = rm_masks(rng, BATCH)[:, 0]
        g, extra, _ = arm(m, c, r, hid)
        loss = rmce(m.plan(c, z, hid, g, extra=extra), z, hid).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return m, time.time() - t


@torch.no_grad()
def evaluate(m, arm, world, ev, swap=None):
    """-> per-context RM-CE (N,), and gate scores (N, S, S) if the arm has them."""
    c, r, z, masks = ev
    out, scores = torch.zeros(len(c)), None
    for a in range(0, len(c), 512):
        b = slice(a, a + 512)
        cb, rb, zb = c[b], r[b], z[b]
        rows = []
        for t in range(N_MASK):
            hid = masks[b, t]
            if swap is not None:                               # gates (and extra) of another context, own context in the plan
                g, extra, s = arm(m, c[swap[b]], r[swap[b]], hid)
            else:
                g, extra, s = arm(m, cb, rb, hid, perm=None if arm.base != "LCDSHUF" else ev_perm(len(cb), a))
            rows.append(rmce(m.plan(cb, zb, hid, (g > 0.5).float() if g is not None else g, extra=extra), zb, hid))
            if t == 0 and s is not None:
                scores = s if scores is None else torch.cat([scores, s])
        out[b] = torch.stack(rows, 1).mean(1)
    return out, scores


def ev_perm(n, a):
    return derange(n, torch.Generator().manual_seed(86_500 + a))


def auroc(scores, true):
    """scores, true (N, S, S) -> mean over contexts of the off-diagonal AUROC."""
    s = scores[:, OFF].numpy(); t = true[:, OFF].numpy() > 0
    out = []
    for si, ti in zip(s, t):
        rk = si.argsort().argsort() + 1.0
        npos, nneg = ti.sum(), (~ti).sum()
        out.append((rk[ti].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return float(np.mean(out))


def boot(x, seed=0, nboot=2000):
    x = np.asarray(x, np.float64)
    rng = np.random.default_rng(seed)
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(nboot)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(est=float(x.mean()), ci95=[float(lo), float(hi)], n=int(len(x)))


ORDER = ["DENSE", "EMPTY", "ORACLE", "LCI", "LCD", "LCDSHUF", "LCIPP", "CNT", "VIS", "RAND1", "RAND2", "RAND3",
         "LCI_k12", "LCD_k12", "LCI_k96", "LCD_k96"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", choices=("pos", "null"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global STEPS, N_EVAL
    if a.smoke:
        STEPS, N_EVAL = 20, 256
    world = World(a.toy)
    erng = np.random.default_rng(86_900 + (0 if a.toy == "pos" else 1))
    c, r, z = world.sample(erng, N_EVAL)
    ev = (c, r, z, rm_masks(erng, N_EVAL, N_MASK))
    swap = derange(N_EVAL, torch.Generator().manual_seed(86_600))
    out_dir = os.path.join(RUNS, f"{a.toy}_s{a.seed}" + ("_smoke" if a.smoke else ""))
    os.makedirs(out_dir, exist_ok=True)
    res = dict(toy=a.toy, seed=a.seed, steps=STEPS, batch=BATCH, lr=LR, n_eval=N_EVAL, n_mask=N_MASK,
               true_edges=K_TRUE, union_true_edges=world.union_edges, arms={})
    helpers, rm = {}, {}
    for name in ORDER:
        k = int(name.split("_k")[1]) if "_k" in name else K_TRUE
        arm = Arm(name, k, world, helpers)
        m, secs = train(arm, world, a.seed, a.toy)
        m.eval()
        rm[name], sc = evaluate(m, arm, world, ev)
        info = dict(k=k, rmce=boot(rm[name].numpy()), train_s=round(secs, 1),
                    params=int(sum(p.numel() for p in m.parameters())),
                    plan_passes=2 if arm.base in ("LCD", "LCDSHUF", "LCIPP") else 1)
        if sc is not None:
            info["auroc_true"] = auroc(sc, world.true[r])
            info["score_sd_over_contexts"] = float(sc[:, OFF].std(0).mean())
        if arm.base in ("LCD", "LCI"):
            sw, _ = evaluate(m, arm, world, ev, swap=swap)
            info["swap"] = boot((sw - rm[name]).numpy())
        if name == "LCD":
            helpers["LCD"] = m
            with torch.no_grad():
                helpers["LCD_rank"] = m.scores(m.prepass(c)).mean(0)
        if name == "LCI":
            with torch.no_grad():
                helpers["LCI_rank"] = m.scores(m.h_const[None]).squeeze(0)
        torch.save(m.state_dict(), os.path.join(out_dir, f"{name}.pt"))
        res["arms"][name] = info
        print(name, json.dumps({kk: (v if not isinstance(v, dict) else v["est"]) for kk, v in info.items()}), flush=True)
    d = lambda x, y: boot((rm[x] - rm[y]).numpy())
    res["delta"] = {f"{x}-{y}": d(x, y) for x, y in (
        ("LCI", "LCD"), ("LCDSHUF", "LCD"), ("CNT", "LCD"), ("LCIPP", "LCD"), ("VIS", "LCD"), ("RAND1", "LCD"),
        ("RAND2", "LCD"), ("RAND3", "LCD"), ("LCD", "ORACLE"), ("LCI", "VIS"), ("EMPTY", "LCI"), ("LCI", "DENSE"),
        ("LCI_k12", "LCD_k12"), ("LCI_k96", "LCD_k96"), ("RAND1", "LCI"))}
    os.makedirs(RES, exist_ok=True)
    fn = os.path.join(RES, f"cd1_{a.toy}_s{a.seed}" + ("_smoke" if a.smoke else "") + ".json")
    json.dump(res, open(fn, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(res["delta"]["LCI-LCD"]))


if __name__ == "__main__":
    main()
