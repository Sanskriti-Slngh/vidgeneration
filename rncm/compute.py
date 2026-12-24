"""R-NCM compute plan v2: every arm of EXPERIMENT_ROADMAP.md, costed explicitly (CPU only, no torch).

Why v2 (audit of compute_v1.py, details in COMPUTE.md):
  - TOK_TRAIN (70 GF) was below 3 x (encode + decode) = 73.8 GF; fixed.
  - The pair cost TOK_PAIR was defined but never used, and counted the three extra decodes at forward cost instead of
    training cost (3x). A pair step is 2 trained encodes + 3 trained decodes = 190.5 GF = 2.58 single steps.
  - "Q-unpaired sees the same videos" contradicted FLOP matching (single steps are cheaper). v2 uses Q-randpair as the
    pair control: identical per-step cost to Q-swap, so the two are matched in FLOPs, steps and videos at once.
  - E2's evaluation counted 3 of its 6 sampler settings; the edit protocol, influence maps, MI probes, FVD features,
    and every fallback run were missing (fallbacks hid inside a 20% contingency that could not hold them).
  - The E1 budget rule could raise tokenizer budgets to 600k without the estimate changing.
  - Evaluation cost is dominated in practice by tracking and legality on CPU, which FLOPs do not see.
v2 therefore (a) lists every arm, sampler, probe and diagnostic as its own row, (b) lists fallbacks as separate
conditional rows that are not part of any approval until triggered, and (c) replaces FLOP estimates by measured
seconds per unit as soon as rncm/results/throughput.json exists (written by the E0 profiling step, end to end:
data generation, forward, backward, optimizer, logging; and evaluation including tracking and legality).

usage: python rncm/compute.py   -> table, and rncm/results/compute.json
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
EFF = 16 * (76.46 + 10.3) / 0.151 * 1e9   # FLOP/s, measured anchor from ncm_bidir/results/profile.json (9.19e12)
OVERHEAD = 1.35                           # contention on a shared GPU, data generation, logging
GF = 1e9

# ---------------------------------------------------------------- unit costs (FLOPs; replaced by measurements)
TOK_ENC, TOK_DEC = 10.3 * GF, 14.3 * GF   # tok_joint conv backbone + 2-layer query transformer (estimate)
TOK_SINGLE = 3 * (TOK_ENC + TOK_DEC)      # trained single video (73.8 GF)
TOK_PAIR = 3 * (2 * TOK_ENC + 3 * TOK_DEC)  # trained pair: 2 encodes, L_pair (2 decodes) + L_swap (1 decode) = 190.5 GF


def tf_fwd(layers, d, tokens):
    return layers * (2 * 12 * d * d * tokens + 4 * d * tokens * tokens)


G_FWD = tf_fwd(8, 320, 320 + 340)         # AO generator forward, 17.4 GF
G_TRAIN = 3 * G_FWD + TOK_ENC             # per training video (frozen tokenizer encodes the target)
PROBE_FWD = tf_fwd(2, 192, 320 + 340)     # small AO probe for the information terms
PROBE_TRAIN = 3 * PROBE_FWD + TOK_ENC

UNITS = dict(tok_single=TOK_SINGLE, tok_pair=TOK_PAIR, gen_train=G_TRAIN, gen_fwd=G_FWD, decode=TOK_DEC,
             probe_train=PROBE_TRAIN)


def load_measured():
    p = os.path.join(HERE, "results", "throughput.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)  # seconds per unit, same keys as UNITS
    return None


MEASURED = load_measured()


def hours(unit, count):
    if MEASURED and unit in MEASURED:
        return MEASURED[unit] * count / 3600 * 1.15  # measured end to end; only contention is added
    return UNITS[unit] * count / EFF / 3600 * OVERHEAD


# ---------------------------------------------------------------- budgets (study 1, fixed before any run)
TOK_BUDGET_GF = 400_000 * TOK_SINGLE      # every tokenizer arm gets the same FLOPs (= 400k single videos)
GEN_VIDEOS = 480_000                      # 3x ncm_mac's 160k
EVAL_CTX_COV, EVAL_K = 256, 16            # coverage: 256 contexts x 16 samples
EVAL_CTX_VAL = 2048                       # ILL / IDN / DET / FVD: 2,048 contexts x 1 sample
SAMPLES = EVAL_CTX_COV * EVAL_K + EVAL_CTX_VAL   # 6,144 per sampler setting
SAMPLERS = {                              # name: generator passes per video
    "forward s=1 (4 passes)": 4, "forward s=2 (8)": 8, "forward s=4 (16)": 16,
    "forward s=1 + fine-to-coarse revision (16)": 16, "forward s=1 + blind revision (16)": 16,
    "forward s=1 + random-block revision (16)": 16, "forward s=2 + fine-to-coarse revision (8+8)": 16}

rows = []


def row(stage, item, unit, count, runs=1, conditional=False):
    h = hours(unit, count)
    rows.append(dict(stage=stage, item=item, runs=runs, gpu_h_each=round(h, 3), gpu_h=round(runs * h, 2),
                     conditional=conditional, basis="measured" if MEASURED and unit in MEASURED else "FLOP estimate"))


# E0: profiling and smoke tests (measured, capped)
rows.append(dict(stage="E0", item="profiling (end-to-end throughput of every unit) + smoke/overfit tests", runs=1,
                 gpu_h_each=1.0, gpu_h=1.0, conditional=False, basis="cap"))
# Study 1 (E1): A, B, C, D, one seed
for arm, unit in (("A tokenizer: residual A* + SQD", "tok_single"), ("B tokenizer: learned-query Q + nested dropout", "tok_single"),
                  ("C tokenizer: Q-swap (50% pairs, single-intervention coupled)", "mix"),
                  ("D tokenizer: Q-randpair (50% pairs, fully redrawn partner)", "mix")):
    if unit == "tok_single":
        row("S1", arm, "tok_single", TOK_BUDGET_GF / TOK_SINGLE)
    else:  # FLOP-matched: half the FLOPs on singles, half on pairs
        row("S1", arm + " - single half", "tok_single", 0.5 * TOK_BUDGET_GF / TOK_SINGLE)
        row("S1", arm + " - pair half", "tok_pair", 0.5 * TOK_BUDGET_GF / TOK_PAIR)
row("S1", "AO generators on A, B, C, D", "gen_train", GEN_VIDEOS, runs=4)
for name, passes in SAMPLERS.items():
    row("S1", f"eval {name}, 4 generators x {SAMPLES} samples", "gen_fwd", SAMPLES * passes, runs=4)
row("S1", "decode all eval samples", "decode", SAMPLES * len(SAMPLERS), runs=4)
row("S1", "information probes (I_within, I_up, TC) per tokenizer, 200k videos", "probe_train", 200_000, runs=4)
row("S1", "tokenizer diagnostics: influence maps (32 videos x 340 tokens x 8 draws) + swap/composition decodes", "decode",
    32 * 340 * 8 + 4096 * 3, runs=4)
row("S1", "edit protocol (coupled factual + counterfactual, 512 contexts, 16 passes)", "gen_fwd", 2 * 512 * 16, runs=4)
# Conditional follow-ups (NOT requested now; each needs its own approval)
row("S2", "confirmation: 2 promoted architectures x 3 seeds (tokenizer + generator), plus evaluation", "gen_train",
    GEN_VIDEOS * 1.0, runs=6, conditional=True)
row("S2", "  ... their tokenizers", "tok_single", TOK_BUDGET_GF / TOK_SINGLE, runs=6, conditional=True)
row("S2", "baselines on the winner's tokens: NCM-forward, MaskGIT x 3 seeds", "gen_train", GEN_VIDEOS, runs=6, conditional=True)
row("S2", "evaluation of S2 runs", "gen_fwd", SAMPLES * 16 * 7, runs=12, conditional=True)
row("FB", "fallback: AO forward-pattern share 70% (if AO harms forward CE), 1 generator", "gen_train", GEN_VIDEOS, conditional=True)
row("FB", "fallback: Q-swap with top-k selection (if midpoint selection degenerates), 1 tokenizer + generator", "tok_single",
    TOK_BUDGET_GF / TOK_SINGLE, conditional=True)
row("FB", "  ... its generator", "gen_train", GEN_VIDEOS, conditional=True)

s1 = round(sum(r["gpu_h"] for r in rows if r["stage"] in ("E0", "S1")), 1)
out = dict(basis="measured" if MEASURED else "FLOP estimate (replace with E0 profiling)", eff_tflops=round(EFF / 1e12, 2),
           overhead=OVERHEAD, unit_GF={k: round(v / GF, 1) for k, v in UNITS.items()},
           tok_videos_seen=dict(single_arm=400_000, paired_arm_singles=200_000, paired_arm_pairs=round(0.5 * TOK_BUDGET_GF / TOK_PAIR)),
           rows=rows, study1_with_E0=s1,
           conditional={k: round(sum(r["gpu_h"] for r in rows if r["stage"] == k), 1) for k in ("S2", "FB")})

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "compute.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("basis:", out["basis"], " units (GF):", out["unit_GF"])
    print("videos seen by tokenizers:", out["tok_videos_seen"])
    for r in rows:
        print(f"{r['stage']:3s} {'(cond) ' if r['conditional'] else ''}{r['runs']:2d} x {r['gpu_h_each']:6.3f} h = {r['gpu_h']:6.2f} h  {r['item']}")
    print("study 1 incl. E0:", s1, "GPU-h;  conditional:", out["conditional"])
