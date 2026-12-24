"""R-NCM research roadmap: compute estimates for every experiment in EXPERIMENT_ROADMAP.md (CPU only, no torch).

All costs are analytic FLOPs converted to TITAN RTX hours with the throughput measured in this repository
(ncm_bidir/results/profile.json, norev_fp16: NCM-size generator, batch 16, fp16 autocast, 0.151 s/step
-> 16 * (76.46 + 10.3) GFLOP / 0.151 s = 9.19 TFLOP/s effective).

Conventions (same as ancm/budget.py):
- transformer forward GFLOP = layers * (2 * 12 d^2 * tokens + 4 d * attended_pairs) / 1e9
- training step = 3 x forward
- tokenizer costs: the existing conv tokenizer tok_joint measures 50.6 GFLOP per training video (ncm_mac/src/flops.py;
  encoder 6.84 GFLOP for 10 frames, decoder 9.52). Every new tokenizer keeps that conv backbone and adds a small
  query transformer (2 layers, width 192, 340 queries over 15x64 patch features): estimated 70 GFLOP per training
  video, 10.3 encode, 14.3 decode. E0 measures the real numbers with FlopCounterMode before any run is sized.
- OVERHEAD multiplies every training figure: data generation, evaluation during training, checkpoints and
  contention on a GPU that is shared with other people's programs.

SUPERSEDED by rncm/compute.py (v2, 2026-12-23); kept unchanged except output name. usage: python rncm/compute_v1.py   -> prints a table and writes rncm/results/compute_v1.json
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
EFF = 16 * (76.46 + 10.3) / 0.151 * 1e9      # FLOP/s, measured anchor (9.19e12)
OVERHEAD = 1.35
GF = 1e9


def tf_fwd(layers, d, tokens, pairs=None):
    pairs = tokens * tokens if pairs is None else pairs
    return layers * (2 * 12 * d * d * tokens + 4 * d * pairs)


def hours(flops):
    return flops / EFF / 3600 * OVERHEAD


# ------------------------------------------------------------------ model classes
# synthetic stage: 64x64 grey, 5 context + 10 generated frames (SM-MNIST protocol of ncm_mac)
TOK_TRAIN = 70 * GF           # per video, reconstruction + quantisation (tok_joint backbone + query head; estimate)
TOK_ENC, TOK_DEC = 10.3 * GF, 14.3 * GF
# swap/intervention training: each example is a pair (2 encodes + 2 decodes, trained) plus one swapped decode
# (trained) -> ~ 2 * TOK_TRAIN + 3 * TOK_DEC per pair. Budgets are matched in FLOPs, so paired arms see fewer
# distinct videos than unpaired arms; the matched-data control (E4-U) isolates that.
TOK_PAIR = 2 * TOK_TRAIN + 3 * TOK_DEC

CTX_TOK, TGT_TOK = 320, 340   # context patch tokens (5 frames x 64 patches), target concepts (4+16+64+256)
G_L, G_D = 8, 320             # generator: 8 layers, width 320 (the proposal's size; ~9.9M block params)
G_FWD = tf_fwd(G_L, G_D, CTX_TOK + TGT_TOK)
G_TRAIN = 3 * G_FWD + TOK_ENC  # frozen tokenizer encodes the 15 frames
G_PARAMS = G_L * 12 * G_D * G_D

# interacting-object stage: 3 objects, 20 frames (5 + 15) -> ~1.4x tokens and tokenizer cost
INT_SCALE = 1.4

# real-video stage (BAIR 64x64 RGB 1+15 frames; CLEVRER 64x64 or 96x128): larger models
R_TOK_TRAIN = 4 * TOK_TRAIN    # RGB, wider tokenizer (~15-20M parameters)
R_TOK_ENC = 4 * TOK_ENC
R_L, R_D, R_TOKENS = 10, 384, 1024
R_G_FWD = tf_fwd(R_L, R_D, R_TOKENS)
R_G_TRAIN = 3 * R_G_FWD + R_TOK_ENC

# ------------------------------------------------------------------ budgets (videos seen per run)
TOK_VIDEOS = 400_000          # fixed by the E3 convergence pilot (cap 600k); tok_joint was still improving at 128k
GEN_VIDEOS = 480_000          # 3x the 160k of ncm_mac (FVD still falling 93 -> 66 from 72k to 160k)
R_TOK_VIDEOS = 600_000
R_GEN_VIDEOS = 1_000_000      # ~23 epochs of BAIR's 43k training videos

def sample_cost(passes, n):    # n generated videos, `passes` generator forwards each, plus decoding
    return n * (passes * G_FWD + TOK_DEC)


def row(exp, item, runs, flops_each, note=""):
    return dict(exp=exp, item=item, runs=runs, gpu_h_each=round(hours(flops_each), 2),
                gpu_h=round(runs * hours(flops_each), 1), note=note)


rows = []
# E0: technical validation (CPU mostly) + GPU smoke and overfit tests of every new code path
rows.append(row("E0", "smoke tests, overfit checks (all new code paths)", 1, 3600 * EFF / OVERHEAD, "<=1 GPU-h by rule"))
# E1: tokenizers A* (residual, 340 codes, SQD) and Q (learned-query, nested dropout); convergence pilot first
rows.append(row("E1", "convergence pilots A* and Q (1 seed each, up to 600k videos)", 2, 600_000 * TOK_TRAIN))
rows.append(row("E1", "tokenizers A*, Q x 2 seeds at the fixed budget", 4, TOK_VIDEOS * TOK_TRAIN))
# E2: generator baselines and the factorisation gap on A* tokens
rows.append(row("E2", "NCM-forward, MaskGIT, AO (any-order), continuous flow on A* x 3 seeds", 12, GEN_VIDEOS * G_TRAIN))
rows.append(row("E2", "evaluation: 4 arms x 3 seeds, step curves (6 settings)", 12, sample_cost(16, 6144) * 3))
rows.append(row("E2", "continuity anchor: existing gen_ncm_10k / gen_maskgit on tok_joint (inference only)", 2, sample_cost(16, 6144)))
# E3: intervention (swap) tokenizers and their controls, plus competitive-mask variant
rows.append(row("E3", "Q-swap, Q-unpaired, Q-randpair, Q-m x 2 seeds", 8, TOK_VIDEOS * TOK_TRAIN))
# E4: AO generator on Q, Q-m, Q-swap, Q-unpaired (A* reused from E2) x 3 seeds
rows.append(row("E4", "AO generator on 4 new tokenizers x 3 seeds", 12, GEN_VIDEOS * G_TRAIN))
rows.append(row("E4", "evaluation incl. step curves and edit protocol", 12, sample_cost(16, 6144) * 4))
# E5: revision samplers on the E4 winner; greedy-revision and SAR-style models need training
rows.append(row("E5", "greedy learned-target revision model x 3 seeds", 3, GEN_VIDEOS * G_TRAIN * 1.3))
rows.append(row("E5", "SAR-style student-forced fine-tune of AO x 3 seeds (+10% of training)", 3, 0.1 * GEN_VIDEOS * G_TRAIN * 2))
rows.append(row("E5", "evaluation: 7 samplers x 3 seeds x 2 compute levels", 42, sample_cost(24, 6144)))
# E6: combination and simplification ablations, predictive-regulariser ablation
rows.append(row("E6", "blocked-upward-feedback training ablation x 3 seeds", 3, GEN_VIDEOS * G_TRAIN))
rows.append(row("E6", "predictive regulariser on tokenizer (stop-grad controlled) x 2 seeds", 2, TOK_VIDEOS * (TOK_TRAIN + G_TRAIN / 3)))
rows.append(row("E6", "  ... generators on it x 3 seeds", 3, GEN_VIDEOS * G_TRAIN))
# E7: interacting-object environment (winners + baselines only)
rows.append(row("E7", "tokenizers (A*, winner) x 2 seeds", 4, TOK_VIDEOS * TOK_TRAIN * INT_SCALE))
rows.append(row("E7", "generators (MaskGIT, NCM-A*, winner, winner-minus-mechanism) x 3 seeds", 12, GEN_VIDEOS * G_TRAIN * INT_SCALE))
rows.append(row("E7", "evaluation", 12, sample_cost(24, 6144) * INT_SCALE))
# E8: real video, per dataset (BAIR first; CLEVRER only if BAIR result warrants)
for ds in ("BAIR-64", "CLEVRER-64"):
    rows.append(row("E8", f"{ds}: tokenizers (residual, winner) x 1 seed", 2, R_TOK_VIDEOS * R_TOK_TRAIN))
    rows.append(row("E8", f"{ds}: generators (MaskGIT, NCM, winner) x 3 seeds", 9, R_GEN_VIDEOS * R_G_TRAIN))
    rows.append(row("E8", f"{ds}: evaluation (5 x 2,048 samples, 16 passes, per run)", 9, 5 * 2048 * (16 * R_G_FWD + 4 * TOK_DEC)))

stages = {"S (synthetic, E0-E6)": ("E0", "E1", "E2", "E3", "E4", "E5", "E6"),
          "I (interacting objects, E7)": ("E7",), "R (real video, E8)": ("E8",)}
summary = {k: round(sum(r["gpu_h"] for r in rows if r["exp"] in v), 1) for k, v in stages.items()}
per_exp = {}
for r in rows:
    per_exp[r["exp"]] = round(per_exp.get(r["exp"], 0) + r["gpu_h"], 1)

out = dict(eff_tflops=round(EFF / 1e12, 2), overhead=OVERHEAD,
           gen=dict(layers=G_L, width=G_D, block_params_M=round(G_PARAMS / 1e6, 2), fwd_GF=round(G_FWD / GF, 1),
                    train_GF_per_video=round(G_TRAIN / GF, 1)),
           real_gen=dict(layers=R_L, width=R_D, block_params_M=round(R_L * 12 * R_D * R_D / 1e6, 1),
                         fwd_GF=round(R_G_FWD / GF, 1), train_GF_per_video=round(R_G_TRAIN / GF, 1)),
           tok=dict(train_GF=TOK_TRAIN / GF, pair_GF=round(TOK_PAIR / GF, 1)),
           budgets=dict(tok_videos=TOK_VIDEOS, gen_videos=GEN_VIDEOS, real_tok_videos=R_TOK_VIDEOS, real_gen_videos=R_GEN_VIDEOS),
           rows=rows, per_experiment=per_exp, per_stage=summary, total=round(sum(summary.values()), 1))

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "compute_v1.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"effective throughput {out['eff_tflops']} TFLOP/s, overhead x{OVERHEAD}")
    print("generator", out["gen"], "\nreal generator", out["real_gen"], "\ntokenizer", out["tok"])
    for r in rows:
        print(f"{r['exp']:3s} {r['runs']:3d} x {r['gpu_h_each']:6.2f} h = {r['gpu_h']:6.1f} h  {r['item']}")
    print("per experiment:", per_exp)
    print("per stage:", summary, " total:", out["total"])
