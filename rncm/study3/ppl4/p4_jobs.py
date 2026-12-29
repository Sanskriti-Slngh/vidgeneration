"""PPL-4 job list in priority order (PROTOCOL_PPL4.md §6). Re-read by p4_sched.py every cycle. Fields as p3_jobs.py.
Priority: the six new-cell trainings (seed 40 cells first), then each cell's primary evaluation (std first: the sampled-
plan generation item every level reads), its scoring, LAT40SG's postq. Every GPU job requires results/s3/ppl4/TESTS_PASSED
and results/s3/ppl4/PREREGISTERED (the committed protocol and analysis script)."""
import os

RNCM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
f = os.path.join
RUNS = f(RNCM, "runs", "s3", "ppl4")
RES = f(RNCM, "results", "s3", "ppl4")
EVAL3 = f(RNCM, "runs", "s3", "eval")
TESTS = f(RES, "TESTS_PASSED")
PREREG = f(RES, "PREREGISTERED")
TP, EP = "study3/ppl4/p4train.py", "study3/ppl4/p4eval.py"
SEEDS = (40, 41)
CELLS = dict(AS=("argmin", "soft"), SH=("sample", "hard"), SS=("sample", "soft"))
GEN = lambda n: f(RUNS, f"gen_{n}", "gen.pt")
EDIR = lambda a: f(RUNS, "eval", a)
PRIMARY_PARTS = "std,swap,cond,ctxdep,ctxuse,postq,prefixce,latency"
TRAIN_WALL_H = 3.4          # operational (§5): set from the pre-launch profile; a clean exit at the limit resumes


def train(name, cell, seed, wall):
    sel, tgt = CELLS[cell]
    return dict(name=f"train_{name}", kind="gpu",
                args=[TP, "--select", sel, "--target", tgt, "--name", name, "--seed", str(seed), "--max_wall_h", str(round(wall - 0.2, 2))],
                done=GEN(name), deps=[TESTS, PREREG], wall_h=wall, mem_gb=5.0, resumable=True)


def evalj(arm, parts, tag, deps, wall, mem=8.4):
    return dict(name=f"eval{tag}_{arm}", kind="gpu", args=[EP, "gen", "--arm", arm, "--parts", parts, "--done", f"DONE_{tag}"],
                done=f(EDIR(arm), f"DONE_{tag}"), deps=[TESTS, PREREG] + deps, wall_h=wall, mem_gb=mem, resumable_kill=True)


def score_e3(name, deps):
    return dict(name=f"scoreE3_{name}", kind="cpu", args=["study3/eval3.py", "score", "--name", name, "--pool", "dev3t"],
                done=f(EVAL3, f"{name}__dev3t", "DONE_score"), deps=deps, wall_h=6.0, restarts=3000)


def score_x(arm, tag, deps):
    return dict(name=f"scoreX{tag}_{arm}", kind="cpu", args=[EP, "score", "--arm", arm, "--done", f"DONE_scoreX{tag}"],
                done=f(EDIR(arm), f"DONE_scoreX{tag}"), deps=deps, wall_h=6.0, restarts=3000)


def jobs():
    J = []
    for s in SEEDS:
        for c in CELLS:
            J.append(train(f"SG{c}_s{s}", c, s, TRAIN_WALL_H))
    for s in SEEDS:
        for c in CELLS:
            a = f"SG{c}_s{s}"
            J.append(evalj(a, PRIMARY_PARTS, "primary", [GEN(a)], 1.7))
            J.append(score_e3(f"P4_{a}", [f(EDIR(a), "DONE_primary")]))
            J.append(score_x(a, "primary", [f(EDIR(a), "DONE_primary")]))
    for s in SEEDS:                                   # AH = PPL-3 LAT40SG: only the new part
        J.append(evalj(f"LAT40SG_s{s}", "postq", "postq", [], 0.3, mem=6.0))
    return J
