"""Analytical against measured, and what each change is worth end to end. raw.json + tiny.json + predictions.json -> results.txt, results.json, ../../figures/where_time_goes.png"""
import json, os
import numpy as np
from lib import PARTS
from analytic import GRIDS, cap
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(f"{H}/raw.json")); P = json.load(open(f"{H}/predictions.json")); TY = json.load(open(f"{H}/tiny.json")); OUT, L_ = {}, []
med = lambda v: float(np.median(v)); iqr = lambda v: f"{1e3 * np.percentile(v, 25):.1f}-{1e3 * np.percentile(v, 75):.1f}"


def say(*a): s = " ".join(map(str, a)); print(s); L_.append(s)


c = R["calibration"]; say(f"calibration: 16-bit matrix product {c['tmacs']:.1f} T multiply-adds/s, memory {c['gbs']:.0f} GB/s, forcing a result {1e3 * med(c['sync']):.2f} ms"); say("load over the run, total CPU % (100 = one core):", [l[1]["cpu_total"] for l in R["load_log"]])
SZ = [L for L in GRIDS if f"size {L}" in R]; S = {}
say("\n# 1. One transformer block, one guidance branch: share of arithmetic (analytical) against share of time (measured)")
for L in SZ:
    s = R[f"size {L}"]; t = {p: med([x[p] for x in s["parts"]]) for p in PARTS}; tot = sum(t.values()); blk = med(s["block"]); pr = P[str(L)]["shares"]; meas = dict(attention=t["attention"], attn_proj=t["qkv"] + t["out"], cross=t["cross"], ffn=t["ffn"], small=t["norm_mod"] + t["rope"]); sh = {k: v / tot for k, v in meas.items()}
    S[L] = dict(block=blk, parts=t, share=sh, dense=med(s["dense"]), sparse={k[7:]: med(v) for k, v in s.items() if k.startswith("sparse")}); gm = P[str(L)]["gmacs_per_forward"] / 30
    say(f"\n{L} tokens: block {1e3 * blk:.1f} ms (middle half {iqr(s['block'])}); parts add up to {tot / blk:.3f} of it"); [say(f"   {k:10s} arithmetic {100 * pr.get(k, 0):4.0f}%   time {100 * sh[k]:4.0f}%   {1e3 * meas[k]:7.1f} ms   rate {gm * pr.get(k, 0) / meas[k] / 1e3:5.1f} T multiply-adds/s") for k in sh]; say("   inside 'small':", {k: f"{1e3 * t[k]:.1f} ms" for k in ("norm_mod", "rope")})
    say("   attention", f"{1e3 * S[L]['dense']:.1f} ms full;", {k: f"{1e3 * v:.1f} ms = {S[L]['dense'] / v:.2f}x" for k, v in S[L]["sparse"].items()})
say("\nself-attention proper, share of time:", {L: f"{100 * S[L]['share']['attention']:.0f}%" for L in SZ})
say("\n# 2. Other ways to run the same block, 7,800 tokens"); v = R["variants 7800"]; b0 = med(v["original"])
for k, q in v.items(): say(f"   {k:22s} {1e3 * med(q):6.1f} ms ({iqr(q)})  {b0 / med(q):.2f}x   change in output {R['variants error'].get(k, 0):.1e}")
g = med(R["guided step pair 7800"]["original"]); gc = med(R["guided step pair 7800"]["compiled"]); st = R["12 guided steps 7800"]; say("\n# 3. Whole model, 7,800 tokens"); say(f"   guided step {g:.2f} s; 30 blocks x 2 branches predicts {60 * S[7800]['block']:.2f} s; with small operations fused {gc:.2f} s = {g / gc:.2f}x, largest output difference {R['compiled model difference']}"); say("   12 steps in a row:", [round(x, 2) for x in st], "last three against first three:", round(np.mean(st[-3:]) / np.mean(st[:3]), 2)); say("   one branch:", round(med(R["one branch 7800"]), 2), "s | guided step at 14,040 tokens:", round(med(R["guided step 14040"]), 2), "s; 60 blocks predict", round(60 * S[14040]["block"], 2)); say("   memory peak, GB:", {k: round(x, 1) for k, x in R.items() if k.startswith("peak")}, "decoder", {k: round(x, 1) for k, x in R["decoder"].items() if "peak" in k})
dec = {7800: med(R["decoder"]["5"]), 14040: med(R["decoder"]["9"])}; tiny = {7800: med(TY["5"]), 14040: med(TY["9"])}; text = 2 * 24 * med(R["text layer"]["layer"]); say(f"\n# 4. Other stages: text encoder {text:.1f} s of arithmetic for two prompts (loading its 11 GB is not measured); decoder", {k: round(x, 1) for k, x in dec.items()}, "s; small decoder", {k: round(x, 2) for k, x in tiny.items()}, "s")
m4 = med(R["full run 4 steps"]); p4 = 4 * g + dec[7800]; say(f"   complete 4-step run with decoder: measured {m4:.1f} s, sum of parts {p4:.1f} s, error {100 * (p4 / m4 - 1):+.1f}%")
say("\n# 5. Whole pipeline: text (cached prompts excluded) + steps + decoder. Speedup against the original, estimated from the measured parts"); E = {}
for L, step in ((7800, g), (14040, med(R["guided step 14040"]))):
    k = S[L]; save20 = 60 * (k["dense"] - min(k["sparse"]["0.2 frame"], k["sparse"]["0.2 tile"])); fuse = step * (1 - gc / g); ideal = 60 * k["dense"] * .8
    for n in (50, 12, 4):
        base = text + n * step + dec[L]; opt = {"fuse small operations (same output)": n * fuse, "sparse attention 20%, as measured": n * save20, "sparse attention 20%, ideal": n * ideal, "small decoder": dec[L] - tiny[L], "both exact and cheap: fuse + small decoder": n * fuse + dec[L] - tiny[L], "fuse + small decoder + sparse": n * (fuse + save20) + dec[L] - tiny[L], "skip half the steps": n / 2 * step, "no guidance in half the steps": n / 4 * step}
        E[f"{L} {n}"] = dict(base=base, **{q: base / (base - x) for q, x in opt.items()}); say(f"\n{L} tokens, {n} steps: {base:.0f} s; steps {100 * n * step / base:.0f}%, decoder {100 * dec[L] / base:.0f}%, text {100 * text / base:.0f}%"); [say(f"   {q:45s} {base / (base - x):.2f}x") for q, x in opt.items()]
a, d = S[7800], S[14040]; a3 = S[32760]["share"]["attention"]; ch = dict(P1=a["share"]["attention"] < .5, P2=10000 <= 14040 * (1 / d["share"]["attention"] - 1) <= 20000, P3=a["share"]["small"] > .05, P4=a["dense"] / min(a["sparse"]["0.2 frame"], a["sparse"]["0.2 tile"]) < 3, P5=max(E[f"7800 {n}"]["sparse attention 20%, as measured"] for n in (50, 12, 4)) < 1.3, P6=dec[7800] / E["7800 4"]["base"] > .25 and dec[7800] / E["7800 50"]["base"] < .1, P7=abs(p4 / m4 - 1) < .1)
say("\nattention reaches half of the time at about", round(14040 * (1 / d["share"]["attention"] - 1)), "tokens (scaled from 14,040) or", round(32760 * (1 / a3 - 1)), "(from 32,760)\n# Predictions:", ch); OUT = dict(sizes=S, e2e=E, step=g, fused=gc, decoder=dec, tiny=tiny, text=text, run4=m4, checks={k: bool(x) for k, x in ch.items()}); json.dump(OUT, open(f"{H}/results.json", "w"), indent=1); open(f"{H}/results.txt", "w").write("\n".join(L_))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
K = [("attention", "Self-attention", "#2a78d6"), ("attn_proj", "Its projections", "#1baf7a"), ("cross", "Text attention", "#eda100"), ("ffn", "Feed-forward", "#4a3aa7"), ("small", "Position, norm, add", "#e34948")]; f, ax = plt.subplots(figsize=(8.6, 4.4)); y, tick = 0, []
for L in SZ:
    for lab, sh in (("arithmetic", P[str(L)]["shares"]), ("measured time", S[L]["share"])):
        x = 0
        for k, _, col in K:
            q = 100 * sh.get(k, 0); ax.barh(y, q, left=x, height=.78, color=col, edgecolor="#fcfcfb", linewidth=2)
            if q >= 6: ax.text(x + q / 2, y, f"{q:.0f}", ha="center", va="center", fontsize=8.5, color="#0b0b0b" if k in ("cross", "attn_proj") else "white")
            x += q
        tick.append((y, f"{L:,} tokens, {lab}" if lab == "arithmetic" else lab)); y += 1
    y += .55
ax.set_yticks([t[0] for t in tick], [t[1] for t in tick], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of one transformer block, %", color="#52514e"); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]; ax.tick_params(length=0); f.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb"); ax.legend([plt.Rectangle((0, 0), 1, 1, color=c_) for *_, c_ in K], [n for _, n, _ in K], ncol=5, loc="lower left", bbox_to_anchor=(-.2, 1.01), frameon=False, fontsize=8.5, handlelength=1, columnspacing=1.2); f.tight_layout(); f.savefig(os.path.join(H, "..", "..", "figures", "where_time_goes.png"), dpi=170)
