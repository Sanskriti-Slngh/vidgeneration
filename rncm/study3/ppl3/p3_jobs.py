"""PPL-3 job list in priority order (PROTOCOL_PPL3.md §6). Re-read by p3_sched.py every cycle. Fields as p2_jobs.py.
Priority: Phase 2 (two-seed pathway arms: training, then their primary evaluations, then the matched arms' ctxdep),
then Phase 1 cost accounting, then Phase 4 (compact planning; G-FLAT call budgets; short-plan coordination last).
Every GPU job requires results/s3/ppl3/TESTS_PASSED."""
import os

RNCM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
f = os.path.join
RUNS = f(RNCM, "runs", "s3", "ppl3")
RES = f(RNCM, "results", "s3", "ppl3")
EVAL3 = f(RNCM, "runs", "s3", "eval")
TESTS = f(RES, "TESTS_PASSED")
TP, EP = "study3/ppl3/p3train.py", "study3/ppl3/p3eval.py"
SEEDS = (40, 41)
GEN = lambda n: f(RUNS, f"gen_{n}", "gen.pt")
EDIR = lambda a: f(RUNS, "eval", a)


def train(name, args, wall):
    return dict(name=f"train_{name}", kind="gpu", args=[TP, "--name", name, "--max_wall_h", str(round(wall - 0.2, 2))] + args,
                done=GEN(name), deps=[TESTS], wall_h=wall, mem_gb=5.0, resumable=True)


def evalj(arm, parts, tag, deps, wall, mem=8.4, low=False):
    j = dict(name=f"eval{tag}_{arm}", kind="gpu", args=[EP, "gen", "--arm", arm, "--parts", parts, "--done", f"DONE_{tag}"],
             done=f(EDIR(arm), f"DONE_{tag}"), deps=[TESTS] + deps, wall_h=wall, mem_gb=mem,
             resumable_kill=True)   # 2026-12-28: completed parts stay on disk; a stopped evaluation is relaunched, not failed
    if low:
        j["low_priority"] = True
    return j


def score_e3(name, deps):
    return dict(name=f"scoreE3_{name}", kind="cpu", args=["study3/eval3.py", "score", "--name", name, "--pool", "dev3t"],
                done=f(EVAL3, f"{name}__dev3t", "DONE_score"), deps=deps, wall_h=6.0, restarts=3000)


def score_x(arm, tag, deps):
    return dict(name=f"scoreX{tag}_{arm}", kind="cpu", args=[EP, "score", "--arm", arm, "--done", f"DONE_scoreX{tag}"],
                done=f(EDIR(arm), f"DONE_scoreX{tag}"), deps=deps, wall_h=6.0, restarts=3000)


def jobs():
    J = []
    # Phase 2 trainings (both seeds; matched to G-LAT-40 / C0 of the same seed). Wall 3.2 h (operational, 12:42 before
    # launch: profile 0.41 s/step alone, four concurrent ~2.8 h each; the clean-exit limit would otherwise force a resume)
    for s in SEEDS:
        J.append(train(f"LAT40SG_s{s}", ["--arm", "lat40", "--seed", str(s), "--prior_path", "blocked"], 3.2))
        J.append(train(f"C0ST_s{s}", ["--arm", "cat", "--seed", str(s), "--beta", "0", "--prior_path", "open"], 3.2))
    # Phase 2 evaluations of the new arms (eval_p2's PPL-2 primary set + realization CE gains + ctxdep)
    for s in SEEDS:
        for a in (f"LAT40SG_s{s}", f"C0ST_s{s}"):
            # 2026-12-28 22:27 (budget nearly spent): same parts, primary outcomes first (std; cond, whose VALID plans ctxdep reads; ctxdep), the long
            # secondary coordination part (p3) last; completed parts are kept, so the order changes nothing else
            J.append(evalj(a, "std,cond,ctxdep,prefixce,swap,ctxuse,latency,p3", "primary", [GEN(a)], 1.7))
            J.append(score_e3(f"P3_{a}", [f(EDIR(a), "DONE_primary")]))
            J.append(score_x(a, "primary", [f(EDIR(a), "DONE_primary")]))
    # matched (existing) arms and every PPL-2 prior arm: per-row context dependence (prior forwards only)
    for s in SEEDS:
        for a in ("LAT40", "C0", "GLAT", "DP", "CA", "CB", "CAB"):
            J.append(evalj(f"{a}_s{s}", "ctxdep", "ctxdep", [], 0.3, mem=6.0))
    # Phase 1.1 / 5.4: call / FLOP / latency accounting
    J.append(dict(name="cost", kind="gpu", args=["study3/ppl3/p3_cost.py"], done=f(RES, "cost.json"), deps=[TESTS], wall_h=0.3, mem_gb=8.4))
    # Phase 4: compact planning (frozen C0 / CB / CAB), G-FLAT call budgets
    for s in SEEDS:
        for a in ("CB", "CAB", "C0"):
            J.append(evalj(f"{a}_s{s}", "compact", "compact", [], 0.8, low=True))
            J.append(score_x(f"{a}_s{s}", "compact", [f(EDIR(f"{a}_s{s}"), "DONE_compact")]))
        J.append(evalj(f"GFLAT_s{s}", "flatcalls", "flatcalls", [], 0.6, low=True))
        J.append(score_x(f"GFLAT_s{s}", "flatcalls", [f(EDIR(f"GFLAT_s{s}"), "DONE_flatcalls")]))
    # Phase 4, last: coordination of a 1-slot plan (B arms, in distribution; C0 out of distribution)
    for s in SEEDS:
        for a in ("CB", "CAB", "C0"):
            J.append(evalj(f"{a}_s{s}", "p3short", "p3short", [f(EDIR(f"{a}_s{s}"), "DONE_compact")], 0.8, low=True))
            J.append(score_e3(f"P3_{a}_s{s}_short1", [f(EDIR(f"{a}_s{s}"), "DONE_p3short")]))
    return J
