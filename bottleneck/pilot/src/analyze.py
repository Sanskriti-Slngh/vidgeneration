"""Checks 1-8 exactly as fixed in PREREGISTRATION.md. -> results.json, printed tables"""
import sys, os, json, numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(HERE)
SITES = (2, 4, 8, 11); PAIRS = [(3, 4), (4, 8), (6, 7), (8, 11)]
SCHED = [(3, 6, 9, 12), (2, 4, 6, 8), (9, 10, 11, 12), (6, 8, 10, 12), (5, 6, 7, 8), (3, 5, 8, 11), (4, 7, 10, 12), (2, 5, 8, 11), (7, 9, 11, 12), (3, 4, 9, 10)]
name = lambda p: "skips_" + "_".join(map(str, p)); FLOOR = ("repeat", "other_process", "other_order")


def ranks(x): x = np.asarray(x); return np.array([(x < a).sum() + ((x == a).sum() - 1) / 2 for a in x])
def spearman(a, b): return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def clip(c):
    run = json.load(open(f"runs_{c}.json")); C = run["cases"]; V = json.load(open(f"video_{c}.json"))["cases"]; L = {int(k): v for k, v in run["local"].items()}
    load = lambda k: np.load(f"latents/{c}/{k}.npy").astype(np.float64).ravel(); Z = load("normal"); nz = np.linalg.norm(Z); dev = lambda k: load(k) - Z
    amp = lambda k: C[k]["final"] / C[k]["put_in"]; R = {}; out = dict(clip=c)
    floor = max(C[k]["final"] for k in FLOOR); vfloor = max(V[k]["rel"] for k in FLOOR)
    R["1 repeatable"] = C["repeat"]["final"] == 0 and C["other_process"]["final"] == 0
    r = {i: amp(f"random1.0%@{i}") / amp(f"random3.0%@{i}") for i in SITES}; R["2 proportional"] = all(1 / 1.2 <= v <= 1.2 for v in r.values()); out["ratio 1% / 3%"] = r
    r = {i: amp(f"randomB3.0%@{i}") / amp(f"random3.0%@{i}") for i in SITES}; R["3 direction"] = all(1 / 1.2 <= v <= 1.2 for v in r.values()); out["second / first random"] = r
    r = {k: {i: amp(f"{k}3.0%@{i}") / amp(f"random3.0%@{i}") for i in SITES} for k in ("skip", "blocks", "scrambled")}; R["4 realistic"] = all(1 / 1.5 <= v <= 1.5 for k in ("skip", "blocks") for v in r[k].values()); out["amplification relative to random, 3%"] = r
    d = {i: dev(f"skip@{i}") for i in range(2, 13)}; add = lambda p: np.linalg.norm(sum(d[i] for i in p)) / nz; quad = lambda p: float(np.sqrt(sum(C[f"skip@{i}"]["final"] ** 2 for i in p)))
    r = {str(p): dict(real=C[name(p)]["final"], sum=add(p), ratio=add(p) / C[name(p)]["final"]) for p in PAIRS}; R["5 combining"] = all(.75 <= v["ratio"] <= 1.25 for v in r.values()); out["two skips"] = r
    ks = [k for k in C if k not in FLOOR + ("normal",)]; r = spearman([C[k]["final"] for k in ks], [V[k]["rel"] for k in ks]); R["6 final video"] = r >= .9; out["latent vs video rank"] = r; out["latent vs 1-SSIM rank"] = spearman([C[k]["final"] for k in ks], [1 - V[k]["ssim"] for k in ks]); out["cases ranked"] = len(ks)
    small = min([C[f"skip@{i}"]["final"] for i in range(2, 13)] + [C[f"random1.0%@{i}"]["final"] for i in SITES]); R["7 above floor"] = small >= 5 * floor; out["floor"] = dict(latent={k: C[k]["final"] for k in FLOOR}, video={k: V[k]["rel"] for k in FLOOR}, smallest_signal=small, tiny_error={i: C[f"floor0.001%@{i}"]["final"] for i in SITES}, text_32bit=dict(latent=C["text_32bit"]["final"], video=V["text_32bit"]["rel"], ssim=V["text_32bit"]["ssim"]))
    steps = range(2, 13); local = np.array([L[i]["skip"] for i in steps]); final = np.array([C[f"skip@{i}"]["final"] for i in steps]); vid = np.array([V[f"skip@{i}"]["rel"] for i in steps]); a = np.exp(np.interp(steps, SITES + (12,), np.log([amp(f"random3.0%@{i}") for i in SITES] + [1.0]))); areal = np.exp(np.interp(steps, SITES + (12,), np.log([amp(f"skip3.0%@{i}") for i in SITES] + [1.0])))
    s = dict(local=spearman(local, vid), velocity_change=spearman([L[i]["velocity_change"] for i in steps], vid), corrected_random=spearman(local * a, vid), corrected_real=spearman(local * areal, vid), final_latent=spearman(final, vid)); R["8a local predicts"] = s["local"] >= .9; R["8b corrected predicts"] = s["corrected_random"] >= .9; out["rank with video error, 11 single skips"] = s
    out["single skips"] = {i: dict(at_step=float(local[j]), final=float(final[j]), amplification=float(final[j] / local[j]), video=float(vid[j]), ssim=V[f"skip@{i}"]["ssim"], psnr=V[f"skip@{i}"]["psnr"], corrected=float(local[j] * a[j] / final[j])) for j, i in enumerate(steps)}
    real = np.array([C[name(p)]["final"] for p in SCHED]); rv = np.array([V[name(p)]["rel"] for p in SCHED]); pred = {"sum of changes": np.array([add(p) for p in SCHED]), "square root of summed squares": np.array([quad(p) for p in SCHED]), "sum of sizes": np.array([sum(C[f"skip@{i}"]["final"] for i in p) for p in SCHED]), "sum of local errors": np.array([sum(L[i]["skip"] for i in p) for p in SCHED])}
    r = {k: dict(rank=spearman(v, real), extra=float(real[v.argmin()] / real.min() - 1), median_ratio=float(np.median(v / real))) for k, v in pred.items()}; R["8c schedules"] = r["sum of changes"]["rank"] >= .8 and r["sum of changes"]["extra"] <= .1; out["predicting schedules"] = r; out["schedules"] = {str(p): dict(final=float(real[j]), predicted=float(pred["sum of changes"][j]), video=float(rv[j]), ssim=V[name(p)]["ssim"], psnr=V[name(p)]["psnr"], sharpness=V[name(p)]["sharpness"], movement=V[name(p)]["movement"]) for j, p in enumerate(SCHED)}
    out["amplification"] = {k: {i: amp(f"{k}@{i}") for i in SITES} for k in ("floor0.001%", "random0.1%", "random1.0%", "random3.0%", "random10.0%", "randomB3.0%", "skip3.0%", "blocks3.0%", "scrambled3.0%", "blocks_natural")}; out["natural size"] = {i: dict(skip=L[i]["skip"], blocks=L[i]["blocks"]) for i in steps}
    V2 = json.load(open(f"video_{c}.json")); out["cost"] = dict(calls=run["calls"], median_call_s=float(np.median(run["call_s"])), max_call_s=max(run["call_s"]), run_wall_min=run["wall_s"] / 60, decode_wall_min=sum(V2["decode_s"]) / 60, videos=len(V2["decode_s"]), peak_gb_model=run["peak_gb"], peak_gb_decoder=V2["peak_gb"], max_rss_gb=run["max_rss_gb"], swap=run["swap"]); out["checks"] = {k: bool(v) for k, v in R.items()}; return out, real


def show(o, d=0):
    for k, v in o.items():
        if isinstance(v, dict) and v and not any(isinstance(x, dict) for x in v.values()): print("  " * d + f"{k}: " + "  ".join(f"{a}={b:.4g}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items()))
        elif isinstance(v, dict): print("  " * d + f"{k}:"); show(v, d + 1)
        else: print("  " * d + f"{k}: {v}")


if __name__ == "__main__":
    O = {}; S = {}
    for c in sys.argv[1:]: O[c], S[c] = clip(c); print("=" * 20); show(O[c])
    if len(S) == 2:
        a, b = S.values(); O["between clips"] = dict(schedule_rank_agreement=spearman(a, b), first_best_on_second=float(b[a.argmin()] / b.min() - 1), second_best_on_first=float(a[b.argmin()] / a.min() - 1), best_first=str(SCHED[a.argmin()]), best_second=str(SCHED[b.argmin()]), spread_first=float(a.max() / a.min()), spread_second=float(b.max() / b.min())); print("=" * 20); show(O["between clips"])
    json.dump(O, open("results.json", "w"), indent=1)
