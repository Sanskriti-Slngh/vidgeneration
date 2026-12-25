"""Study 2 audit A2 (CPU only, exploratory, study-1 dev pool; not a preregistered analysis).
Characterizes the study-1 generators' actual code errors (fwd2 samples saved by s1_eval.py) for arms A and B.

Part 1 - the 44 dev contexts (of 2,048) whose future is fully determined by the context (the only ones where the
         tokenizer's code of the recorded future is the unique correct answer at code level):
         per-level mismatch rate between generated and oracle codes; severity of mismatches in code-embedding space
         (relative to random code pairs); decoded consequence of substituting the generated level g into the oracle
         code set (natural error) vs the same positions replaced by uniformly random codes (random error).
Part 2 - all 2,048 contexts: re-encoding consistency. c' = E(D(c)); share of tokens per level with c' != c for
         generated code sets and for the tokenizer's own codes of real videos (self-consistency baseline).
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study2/audit/a2_natural_errors.py"""
import os, sys, json, pickle, numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import models as Mo, simcoupled as S  # noqa
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ncm_mac", "src"))
import probe
torch.set_grad_enabled(False)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a2_natural_errors.json")
ev = pickle.load(open(os.path.join(HERE, "runs", "evalsets", "dev_3142271_2048_64_train_16.pkl"), "rb"))
det_ctx = np.flatnonzero(ev.det.all((1, 2)).numpy())
loc = probe.load_probe()[1].cpu().float()
BS = 64
CACHE = os.path.join(HERE, "runs", "study2_audit"); os.makedirs(CACHE, exist_ok=True)
def cached(key, fn):
    """the VM's native CPU crashes (exit 3221225477) restart this script; every heavy result is cached so a restart resumes"""
    f = os.path.join(CACHE, key + ".pt")
    if os.path.exists(f): return torch.load(f, weights_only=False)
    v = fn(); torch.save(v, f + ".tmp"); os.replace(f + ".tmp", f); return v
def enc_c(t, x, key): return torch.cat([cached(f"{key}_enc{i}", lambda: enc(t, x[i:i + 256])) for i in range(0, len(x), 256)])
def reenc_c(t, c, key): return torch.cat([cached(f"{key}_re{i}", lambda: enc(t, dec(t, c[i:i + 256]))) for i in range(0, len(c), 256)])

def load(arm):
    t = Mo.make_tokenizer(arm); t.load_state_dict(torch.load(os.path.join(HERE, "runs", "s1", f"tok_{arm}", "tok.pt"), map_location="cpu")); return t.eval()
def enc(t, x): return torch.cat([torch.cat(t.encode(x[i:i + BS]), 1) for i in range(0, len(x), BS)])
def dec(t, c): return torch.cat([t.decode(Mo.split_codes(c[i:i + BS])).float().clamp(0, 1) for i in range(0, len(c), BS)])
def psnr(a, b): return (10 * torch.log10(1 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10)))
def pos_err(fr, idx):
    """mean px error of locator detections vs true positions (unordered, best assignment per frame), frames 5..14"""
    d = torch.cat([loc(fr[i:i + 256].reshape(-1, 64, 64)).float() for i in range(0, len(fr), 256)]).view(len(fr), 10, 2, 2)
    p = ev.pos[idx][:, 1:].float()
    e1 = (d - p).norm(dim=-1).mean(-1); e2 = (d - p.flip(2)).norm(dim=-1).mean(-1)
    return torch.minimum(e1, e2).mean(1)
def code_vec(t, arm, g, c):
    if arm == "A": return t.tok.vq.cb(g)[c]
    return t.vq.cb[g][c]

res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for arm in "AB":
    if arm in res and "reencode_change_rate_generated" in res[arm]:
        continue
    t = load(arm)
    gen = torch.load(os.path.join(HERE, "runs", "s1", "eval", f"{arm}_gen", "fwd2.pt"), weights_only=False)["codes"]
    x = ev.frames[:, 5:].float()
    r = res.get(arm) or dict(n_det_contexts=int(len(det_ctx)))
    if "per_level_substitution" not in r:  # part 1
        xo = x[det_ctx]; co = enc(t, xo); cg = gen[det_ctx]
        clean = dec(t, co)
        r["oracle_recon_psnr"] = float(psnr(clean, xo).mean()); r["oracle_recon_pos_err"] = float(pos_err(clean, det_ctx).mean())
        fg = dec(t, cg); r["generated_psnr_vs_truth"] = float(psnr(fg, xo).mean()); r["generated_pos_err"] = float(pos_err(fg, det_ctx).mean())
        lv = []
        g_rng = torch.Generator().manual_seed(0)
        for g in range(4):
            s = slice(Mo.OFFS[g], Mo.OFFS[g + 1])
            mm = (cg[:, s] != co[:, s])
            vo, vg = code_vec(t, arm, g, co[:, s]), code_vec(t, arm, g, cg[:, s])
            rnd = torch.randint(0, Mo.VOCAB, co[:, s].shape, generator=g_rng)
            vr = code_vec(t, arm, g, rnd)
            dn = (vg - vo).norm(dim=-1)[mm]; dr = (vr - vo).norm(dim=-1)[rnd != co[:, s]]
            nat = co.clone(); nat[:, s] = cg[:, s]
            ran = co.clone(); ran[:, s] = torch.where(mm, rnd, co[:, s])
            fn, fr_ = dec(t, nat), dec(t, ran)
            lv.append(dict(level=g, mismatch_rate=float(mm.float().mean()),
                           emb_dist_natural_over_random=float(dn.mean() / dr.mean()),
                           natural_psnr_vs_clean=float(psnr(fn, clean).mean()), random_same_positions_psnr_vs_clean=float(psnr(fr_, clean).mean()),
                           natural_pos_err=float(pos_err(fn, det_ctx).mean()), random_same_positions_pos_err=float(pos_err(fr_, det_ctx).mean())))
            print(arm, lv[-1], flush=True)
        r["per_level_substitution"] = lv
        res[arm] = r; json.dump(res, open(OUT, "w"), indent=1)
    # ---------------- part 2: re-encoding consistency, all contexts
    c_real = enc_c(t, x, f"{arm}_real")
    rc_real = reenc_c(t, c_real, f"{arm}_real")
    rc_gen = reenc_c(t, gen, f"{arm}_gen")
    r["reencode_change_rate_real"] = [float((rc_real[:, Mo.OFFS[g]:Mo.OFFS[g + 1]] != c_real[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]).float().mean()) for g in range(4)]
    r["reencode_change_rate_generated"] = [float((rc_gen[:, Mo.OFFS[g]:Mo.OFFS[g + 1]] != gen[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]).float().mean()) for g in range(4)]
    res[arm] = r
    print(arm, json.dumps({k: v for k, v in r.items() if k != "per_level_substitution"}), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
