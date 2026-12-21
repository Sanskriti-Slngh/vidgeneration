"""results/raw.json -> results/summary.md, results/summary.json, results/bottleneck.png. python analyze.py [folder]"""
import json, math, os, statistics as st, sys
import wan_dit as M
D = sys.argv[1] if len(sys.argv) > 1 else "results"; R = json.load(open(f"{D}/raw.json")); B = {k: v for k, v in R["block"].items() if "repeated" not in k and "64-bit" not in k}; S = sorted(B.items(), key=lambda x: x[1]["tokens"]); N = [v["tokens"] for _, v in S]; out = []; J = {}; P = lambda s="": out.append(s)
FASTER = 2.19  # best case reported for a FlashAttention kernel written for Turing against PyTorch's kernel (github.com/ssiu/flash-attention-turing, on a T4)
def shares(v, speedup=1.0):
    p = dict(v["parts_ms"]); p[M.KERNEL] /= speedup; t = sum(p.values()); return dict(kernel=p[M.KERNEL] / t, self=(p[M.KERNEL] + p[M.PROJ] + p[M.POS]) / t, all=(p[M.KERNEL] + p[M.PROJ] + p[M.POS] + p[M.CROSS]) / t, ffn=p[M.FEED] / t, other=p[M.NORM] / t)
H = {k: shares(v) for k, v in S}; pc = lambda x: f"{x:.0%}"
def slope(part, lo):
    q = [(math.log(v["tokens"]), math.log(v["parts_ms"][part])) for _, v in S if v["tokens"] >= lo]
    if len(q) < 2: return float("nan")
    mx, my = (st.mean(c) for c in zip(*q)); return sum((x - mx) * (y - my) for x, y in q) / sum((x - mx) ** 2 for x, _ in q)
def crossing(k):
    """tokens where the share passes one half, interpolated on a log scale"""
    q = [(v["tokens"], H[n][k]) for n, v in S]
    if q[0][1] >= .5: return f"below {q[0][0]:,}", q[0][0]
    for (a, x), (b, y) in zip(q, q[1:]):
        if x < .5 <= y: c = math.exp(math.log(a) + (.5 - x) / (y - x) * math.log(b / a)); return f"about {round(c, -2):,.0f}", c
    return f"not reached by {q[-1][0]:,}", math.inf
big = next((k for k, v in S if v["tokens"] == 75600), None); mid = next((k for k, v in S if v["tokens"] == 32760), None)

# 1. can the timings be trusted?
V = {}
def check(name, value, ok): V[name] = [value, None if ok is None else bool(ok)]
spread = {k: max(abs(x / v["total_ms"] - 1) for x in v["plain_ms"]) for k, v in S if v["tokens"] >= 7800}; check("repeats within 5% of the median (7,800 tokens and more)", f"largest {max(spread.values()):.1%}" if spread else "missing", max(spread.values()) <= .05 if spread else None)
over = {k: st.median(v["marked_ms"]) / v["total_ms"] - 1 for k, v in S if v["tokens"] >= 7800}; check("time marks change the total by at most 3%", f"largest {max(over.values(), key=abs):+.1%}" if over else "missing", max(map(abs, over.values())) <= .03 if over else None)
fu = {k: 30 * B[k]["total_ms"] / st.median(v["ms"]) - 1 for k, v in R["full"].items() if k in B}; check("30 x one block within 10% of the whole transformer", ", ".join(f"{B[k]['tokens']:,}: {x:+.1%}" for k, x in fu.items()) or "missing", max(map(abs, fu.values())) <= .1 if fu else None)
rep = next(((k, v) for k, v in R["block"].items() if "repeated" in k), None); dr = rep[1]["total_ms"] / B[rep[0].replace(", repeated", "")]["total_ms"] - 1 if rep else None; check("same size measured again later within 5%", f"{dr:+.1%}" if rep else "missing", abs(dr) <= .05 if rep else None)
n = R["numeric"]; check("FP16 finite and within 2% of 32 bits", f"{n['fp16_error']:.2%} ({n['weights']} weights)" if n else "missing", n["finite"] and n["fp16_error"] <= .02 if n else None)
valid = all(x[1] for x in V.values()); broken = [k for k, x in V.items() if x[1] is False]

# 2. is the published bottleneck there?
Q = {}
def claim(name, value, ok): Q[name] = [value, None if ok is None else bool(ok)]
claim("R1. Self-attention is at least 70% of a block at 75,600 tokens (DSA: 79%)", pc(H[big]["self"]) if big else "not measured", H[big]["self"] >= .7 if big else None)
claim("R2. Its share grows with every size, and is over half at 32,760 tokens", " ".join(pc(H[k]["self"]) for k, _ in S), H[mid]["self"] > .5 and all(H[a]["self"] < H[b]["self"] for (a, _), (b, _) in zip(S, S[1:])) if mid else None)
a, f = slope(M.KERNEL, 20000), slope(M.FEED, 7000); claim("R3. Attention kernel grows as tokens^1.8 to 2.1 (from 23,296), feed-forward as tokens^0.9 to 1.1", f"{a:.2f}, {f:.2f}", 1.8 <= a <= 2.1 and .9 <= f <= 1.1 if big else None)
w = shares(B[big], FASTER) if big else None; claim(f"R4. Still at least half at 75,600 tokens if the kernel were {FASTER} times faster", pc(w["self"]) if big else "not measured", w["self"] >= .5 if big else None)
T = {}
for k, v in S:  # decoder: first latent frame, second, then steady
    size = "720p" if v["grid"][1] == 45 else "480p"; d = next((R["decoder"][f"{size} {p}"] for p in ("FP32", "FP16") if f"{size} {p}" in R["decoder"]), None)
    if d: m = d["ms"][-1]; h, w_ = d["latent"]; dec = (m[0] + m[1] + (v["grid"][0] - 2) * st.mean(m[2:])) * v["grid"][1] * v["grid"][2] * 4 / (h * w_) / 1e3; one = 30 * v["total_ms"] / 1e3; T[k] = dict(decode_s=dec, branch_s=one, d50=dec / (dec + 100 * one), d4=dec / (dec + 4 * one))
small = next((k for k, v in S if v["tokens"] == 7800), None)
claim("R5. Decoder under 10% of a 50-step run at every size, over 20% of a 4-step run at 7,800 tokens", f"50 steps: up to {max(t['d50'] for t in T.values()):.0%}; 4 steps: {T[small]['d4']:.0%}" if small in T else "not measured", max(t["d50"] for t in T.values()) < .1 and T[small]["d4"] > .2 if small in T else None)
r1, r2, r3 = (Q[k][1] for k in list(Q)[:3]); s = H[big]["self"] if big else None
verdict = "NO CONCLUSION: " + ("failed: " + "; ".join(broken) if broken else "some checks are missing") if not valid else "NO CONCLUSION: 75,600 tokens was not measured" if big is None else "REPRODUCED" + ("" if Q[list(Q)[3]][1] else ", but only because of this card's slower attention kernel (R4 failed)") if r1 and r2 and r3 else "NOT REPRODUCED on this GPU" if s < .5 else "PARTLY REPRODUCED: attention is the largest part, but R1, R2 or R3 failed"
P(f"# Result: {verdict}\n"); P(f"{R['env']['gpu']}, PyTorch {R['env']['torch']}, {R['weights'].split('/')[-1]} weights, {R['used_s'] / 60:.1f} minutes.\n")
P("| video | tokens | one block | attention kernel | self-attention, all of it | with text attention | feed-forward | norms etc. | speedup if the kernel were free | peak memory |\n|---|---|---|---|---|---|---|---|---|---|")
for k, v in S: h = H[k]; P(f"| {k} | {v['tokens']:,} | {v['total_ms']:.0f} ms | {pc(h['kernel'])} | **{pc(h['self'])}** | {pc(h['all'])} | {pc(h['ffn'])} | {pc(h['other'])} | {1 / (1 - h['kernel']):.1f}x | {v['peak_gb']:.1f} GiB |")
P(f"\nSelf-attention passes half of the block at {crossing('self')[0]} tokens; its kernel alone at {crossing('kernel')[0]}.")
if big: h = H[big]; P(f"\nAt 75,600 tokens: attention with text / feed-forward / other = {pc(h['all'])} / {pc(h['ffn'])} / {pc(h['other'])}. DSA, same model, H100 and FlashAttention: 79 / 13 / 8. It does not say which parts it counts as attention.")
P("\n## Published claims\n\n| claim | measured | |\n|---|---|---|"); [P(f"| {k} | {v[0]} | {'not tested' if v[1] is None else 'holds' if v[1] else '**fails**'} |") for k, v in Q.items()]
P("\n## Can the timings be trusted?\n\n| check | measured | |\n|---|---|---|"); [P(f"| {k} | {v[0]} | {'missing' if v[1] is None else 'pass' if v[1] else '**fail**'} |") for k, v in V.items()]
if T: P("\n## Decoder against transformer (calculated from the measured parts; text encoder left out)\n\n| video | one pass, 30 blocks | decoding | decoder share, 50 steps with guidance | 4 steps without |\n|---|---|---|---|---|"); [P(f"| {k} | {t['branch_s']:.1f} s | {t['decode_s']:.0f} s | {pc(t['d50'])} | {pc(t['d4'])} |") for k, t in T.items()]
if R["decoder"]: P("\nPer 4 video frames: " + "; ".join(f"{k} {v['ms'][-1][-1]:.0f} ms, {v['peak_gb']:.1f} GiB" for k, v in R["decoder"].items()) + ".")
x = next((v for k, v in R["block"].items() if "64-bit" in k), None)
if x and mid: P(f"\nRotary positions in 64 bits, as in the official code: {x['parts_ms'][M.POS]:.0f} ms instead of {B[mid]['parts_ms'][M.POS]:.0f} ms per block at 32,760 tokens.")
if R["skipped"]: P(f"\nSkipped: {R['skipped']}")
J = dict(verdict=verdict, shares=H, claims=Q, checks=V, decoder=T, crossing_self=crossing("self"), slopes=dict(kernel=a, ffn=f)); json.dump(J, open(f"{D}/summary.json", "w"), indent=1); open(f"{D}/summary.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
G = [("Attention kernel", [M.KERNEL], "#2a78d6"), ("Rest of self-attention", [M.PROJ, M.POS], "#1baf7a"), ("Text attention", [M.CROSS], "#eda100"), ("Feed-forward", [M.FEED], "#008300"), ("Norms, modulation, adds", [M.NORM], "#4a3aa7")]; ink, soft = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": soft}); fig, (l, r) = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor="#fcfcfb", gridspec_kw=dict(width_ratios=[1.25, 1])); left = [0] * len(S)
for name, ps, c in G:
    w = [100 * sum(v["parts_ms"][p] for p in ps) / sum(v["parts_ms"].values()) for _, v in S]; l.barh(range(len(S)), w, left=left, color=c, edgecolor="#fcfcfb", linewidth=2, height=.7, label=name)
    if name == "Attention kernel": [l.text(2, i, f"{x:.0f}%", va="center", color="white", weight="bold") for i, x in enumerate(w) if x > 9]
    left = [a + b for a, b in zip(left, w)]
    r.plot(N, [sum(v["parts_ms"][p] for p in ps) for _, v in S], color=c, lw=2, marker="osD^v"[[g[0] for g in G].index(name)], ms=7, label=name)
l.set_yticks(range(len(S)), [f"{v['tokens']:,}\n{k.split(' (')[0]}" for k, v in S]); l.invert_yaxis(); l.set_xlim(0, 100); l.set_xlabel("share of one transformer block, %"); l.set_title("Where the time goes, by number of video tokens", loc="left", fontsize=11); l.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.45, -.13), fontsize=9)
r.set_xscale("log"); r.set_yscale("log"); r.set_xticks(N, [f"{n / 1000:.0f}k" for n in N]); r.minorticks_off(); r.set_xlabel("video tokens (log scale)"); r.set_ylabel("ms per block (log scale)"); r.set_title("Only the attention kernel grows with the square", loc="left", fontsize=11) if a > 1.7 else r.set_title("Time per block", loc="left", fontsize=11); r.grid(axis="y", color="#e1e0d9", lw=.7)
for x in (l, r): x.set_facecolor("#fcfcfb"); [x.spines[s].set_visible(False) for s in ("top", "right", "left")]; x.tick_params(length=0)
fig.tight_layout(); fig.savefig(f"{D}/bottleneck.png", dpi=160)
