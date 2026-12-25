"""Study 2 shared setup (prereg/S2.md). Importing this module routes the GPU ledger and the crash log to Study 2's own
files (results/s2/), so no Study 2 process writes to Study 1's ledger. Pools: dev2, det2, mcal2 (approved); confirm2 and
Study 1's final pool stay sealed (tools/splits.py)."""
import os, pickle, sys
import numpy as np
import torch

S2 = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(S2)
RES2 = os.path.join(RNCM, "results", "s2")
RUNS2 = os.path.join(RNCM, "runs", "s2")
os.makedirs(RES2, exist_ok=True); os.makedirs(RUNS2, exist_ok=True)
os.environ["RNCM_LEDGER"] = os.path.join(RES2, "gpu_ledger.json")
os.environ["RNCM_LEDGER_CAP"] = "12.0"
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES2, "cpu_crash_log.jsonl")
for p in (RNCM, os.path.join(RNCM, "tools"), S2):
    if p not in sys.path:
        sys.path.insert(0, p)
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import splits, ledger  # noqa: E402
import tok2  # noqa: E402

assert ledger.PATH == os.environ["RNCM_LEDGER"] and ledger.CAP_H == 12.0, "Study 2 must use its own ledger"
MEM_TRAIN, MEM_EVAL = 0.30 * 24, 0.35 * 24      # GiB per process (prereg §7)
TOK_STREAM = 10_000                              # Study 1's tokenizer stream: identical training data (prereg §1)
GEN_SEED = 40                                    # all 240k generators: Source(1000 * seed), torch seed = seed


# ------------------------------------------------------------------------------------------------------------ pools
def dev2():
    return S.EvalSet.cached("dev2", splits.seed("dev2"), 2048, 64, "train", 16)


def mcal2():
    return S.EvalSet.cached("mcal2", splits.seed("mcal2"), 512, 0, "train", 0)


def det2(n=512):
    """n contexts whose future (frames 5..14) is fully determined by the context: no wall draw at t in [4, 13] for
    either digit (rejection sampling from seed det2). Same fields as EvalSet; refs are 4 copies of the unique future."""
    p = os.path.join(RNCM, "runs", "evalsets", f"det2_{splits.seed('det2')}_{n}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    rng = np.random.default_rng(splits.seed("det2"))
    bank, lab = S.digits(False)
    keep = dict(ids=[], st=[], U=[])
    while sum(len(a) for a in keep["ids"]) < n:
        m = 4096
        ids = S.sample_ids(rng, m, lab, "train"); st = S.sample_state(rng, m); U = rng.random((m, 2, S.KMAX, 2))
        evt = S.simulate(st, U, S.T_ALL)["evt"]
        ok = ~((evt >= S.FUT_LO) & (evt <= S.FUT_HI)).any((1, 2))
        keep["ids"].append(ids[ok]); keep["st"].append(st[ok]); keep["U"].append(U[ok])
    ids, st, U = (np.concatenate(keep[k])[:n] for k in ("ids", "st", "U"))
    e = S.EvalSet.__new__(S.EvalSet)
    g = bank[ids].astype(np.float32) / 255.0
    ctx = S.simulate(st, U, 4)
    full = S.simulate(st, U, S.T_ALL, g)
    e.state4, e.cnt4 = ctx["state"], ctx["cnt"]
    e.frames = torch.from_numpy(full["frames"])
    e.pos = torch.from_numpy(full["pos"][:, 4:]).float()
    e.glyphs, e.labels = torch.from_numpy(g), torch.from_numpy(lab[ids])
    e.n, e.seed, e.mode = n, splits.seed("det2"), "det2"
    e.refs = e.pos[:, None].expand(-1, 4, -1, -1, -1).clone()
    e.sim_samples = None
    e.graphs = e._graphs_chunked()
    e.det = torch.tensor([[[t <= gr["first_bounce"] for gr in e.graphs[i]] for t in range(11)] for i in range(n)])
    assert bool(e.det.all()), "det2 contains a context whose future is not determined"
    with open(p + ".tmp", "wb") as f:
        pickle.dump(e, f)
    os.replace(p + ".tmp", p)
    return e


def alt_futures(ev, seed, n_ctx):
    """One alternative valid future per context 0..n_ctx-1 of EvalSet ev (frames 5..14 and positions 4..14), drawn
    from the frame-4 state with fresh uniforms (as EvalSet.futures / ceiling_items). Labelled ORACLE-sim wherever used."""
    rng = np.random.default_rng(seed)
    st = ev.state4[:n_ctx]
    U = rng.random((n_ctx, 2, S.KMAX, 2))
    r = S.simulate(st, U, 11, ev.glyphs[:n_ctx].numpy())
    return torch.from_numpy(r["frames"][:, 1:]), torch.from_numpy(r["pos"]).float()


# ------------------------------------------------------------------------------------------------------------ models
def tok_path(arm):
    if arm in ("A", "B"):
        return os.path.join(RNCM, "runs", "s1", f"tok_{arm}", "tok.pt")
    return os.path.join(RUNS2, f"tok_{arm}", "tok.pt")


def load_tok(arm, path=None, dev="cuda"):
    t = tok2.make(arm)
    t.load_state_dict(torch.load(path or tok_path(arm), map_location="cpu"))
    return t.to(dev).eval()


def load_gen(path, dev="cuda"):
    g = Mo.AOGen()
    g.load_state_dict(torch.load(path, map_location="cpu"))
    return g.to(dev).eval()


@torch.no_grad()
def encode(tok, x, ctx_tok=None, bs=256, dev="cuda"):
    """frames (N, 15, 64, 64) -> codes (N, 340) of frames 5..14 and context latents (N, 64, 5, 8, 8) of frames 0..4
    (from ctx_tok if given: the context-encoder control)."""
    cs, xs = [], []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            cs.append(torch.cat(tok.encode(xb[:, 5:]), 1))
            xs.append((ctx_tok or tok).context(xb[:, :5]).float())
    return torch.cat(cs), torch.cat(xs)


@torch.no_grad()
def decode(tok, codes, upto=3, bs=256):
    out = []
    for i in range(0, len(codes), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(tok.decode(Mo.split_codes(codes[i:i + bs]), upto=upto).float().clamp(0, 1).cpu())
    return torch.cat(out)


def u8(fr):
    return (fr.float().clamp(0, 1) * 255).round().byte()
