"""PPL-2 job list in priority order (PROTOCOL_PPL2.md §5). Re-read by p2_sched.py every cycle. Fields as s3_jobs.py:
name, kind (gpu / cpu), args (script relative to rncm/ + arguments), done (file), deps (files), wall_h, mem_gb.
Gates: TESTS_PASSED (every GPU job), stage1_readout.json (G-LAT-40 / 2 x 2 trainings), beta_selection.json
(2 x 2 trainings; CA / CAB read beta* from it)."""
import json, os

RNCM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
f = os.path.join
RUNS = f(RNCM, "runs", "s3", "ppl2")
RES = f(RNCM, "results", "s3", "ppl2")
EVAL3 = f(RNCM, "runs", "s3", "eval")
TESTS = f(RES, "TESTS_PASSED")
STAGE1 = f(RES, "stage1_readout.json")
BETA = f(RES, "beta_selection.json")
TP, EP, AP = "study3/ppl2/train_p2.py", "study3/ppl2/eval_p2.py", "study3/ppl2/p2_analyze.py"
SEEDS = (40, 41)
BETAS = ("0", "0.1", "0.3", "1")
GEN = lambda n: f(RUNS, f"gen_{n}", "gen.pt")
EDIR = lambda a: f(RUNS, "eval", a)


def train(name, args, done, deps, wall):
    return dict(name=f"train_{name}", kind="gpu", args=[TP, "--name", name, "--max_wall_h", str(round(wall - 0.2, 2))] + args,
                done=done, deps=[TESTS] + deps, wall_h=wall, mem_gb=5.0, resumable=True)   # 2026-12-28 00:55: measured peak 3.48 GiB allocated (profile_CAB; Study 2's 7.2 was the inherited default); +2 GB margin unchanged


def evalj(arm, parts, tag, deps, wall):
    return dict(name=f"eval{tag}_{arm}", kind="gpu", args=[EP, "gen", "--arm", arm, "--parts", parts, "--done", f"DONE_{tag}"],
                done=f(EDIR(arm), f"DONE_{tag}"), deps=[TESTS] + deps, wall_h=wall, mem_gb=8.4)


def score_e3(arm, marker, deps):
    """eval3's own scoring of runs/s3/eval/P2_<arm>__dev3t (fwd2 + nested / coupled tracking)."""
    return dict(name=f"scoreE3{marker}_{arm}", kind="cpu", args=["study3/eval3.py", "score", "--name", f"P2_{arm}", "--pool", "dev3t"] +
                (["--marker", marker] if marker else []), done=f(EVAL3, f"P2_{arm}__dev3t", "DONE_score" + marker), deps=deps, wall_h=6.0, restarts=3000)


def score_x(arm, tag, deps):
    return dict(name=f"scoreX{tag}_{arm}", kind="cpu", args=[EP, "score", "--arm", arm, "--done", f"DONE_scoreX{tag}"],
                done=f(EDIR(arm), f"DONE_scoreX{tag}"), deps=deps, wall_h=6.0, restarts=3000)


def beta_star():
    if not os.path.exists(BETA):
        return None
    return json.load(open(BETA, encoding="utf-8"))


def jobs():
    J = []
    # Stage I: dedicated prior
    for s in SEEDS:
        J.append(train(f"DP_s{s}", ["--arm", "dprior", "--seed", str(s), "--glat_seed", str(s)], GEN(f"DP_s{s}"), [], 1.8))
    # beta pilot (seed 39, first 120k videos of the 240k schedule)
    for b in BETAS:
        J.append(train(f"PIL_b{b}", ["--arm", "cat", "--seed", "39", "--beta", b, "--stop_videos", "120000"],
                       f(RUNS, f"gen_PIL_b{b}", "gen_stop.pt"), [], 1.3))
    for b in BETAS:
        a = f"PIL_b{b}"
        J.append(evalj(a, "pilot", "pilot", [f(RUNS, f"gen_{a}", "gen_stop.pt")], 0.5))
        J.append(score_x(a, "pilot", [f(EDIR(a), "DONE_pilot")]))
    J.append(dict(name="pilot_select", kind="cpu", args=[AP, "--pilot"], done=BETA,
                  deps=[f(EDIR(f"PIL_b{b}"), "DONE_scoreXpilot") for b in BETAS], wall_h=0.5))
    # Stage I evaluation (primary) + its references
    for s in SEEDS:
        J.append(evalj(f"GLAT_s{s}", "ctxuse,latency", "primary", [], 0.5))
        J.append(evalj(f"DP_s{s}", "std,cond,ctxuse,latency", "primary", [GEN(f"DP_s{s}")], 0.8))
        J.append(score_e3(f"DP_s{s}", "_std", [f(EDIR(f"DP_s{s}"), "DONE_primary")]))
        J.append(score_x(f"DP_s{s}", "primary", [f(EDIR(f"DP_s{s}"), "DONE_primary")]))
    J.append(dict(name="stage1_readout", kind="cpu", args=[AP, "--stage1"], done=STAGE1,
                  deps=[f(EVAL3, f"P2_DP_s{s}__dev3t", "DONE_score_std") for s in SEEDS] +
                       [f(EDIR(f"DP_s{s}"), "DONE_scoreXprimary") for s in SEEDS] + [f(EDIR(f"GLAT_s{s}"), "DONE_primary") for s in SEEDS],
                  wall_h=0.5))
    # baseline G-FLAT s41 (independent of Stage I)
    J.append(train("GFLAT_s41", ["--arm", "flat", "--seed", "41"], f(RNCM, "runs", "s3", "gen_GFLAT_s41", "gen.pt"), [], 2.1))
    # Stage II trainings
    bs = beta_star()
    cat_ok = bs is not None and bs.get("categorical_functional", False)
    # amendment 2026-12-28 00:10 (PROTOCOL_PPL2.md §5, A1): the primary 2 x 2 (P1-P6) trains before the secondary
    # G-LAT-40 under contention (user instruction: prioritize matched two-seed primary comparisons); no Stage II run started
    if cat_ok:
        for s in SEEDS:
            for c, beta, nd in (("C0", "0", False), ("CB", "0", True), ("CA", str(bs["beta_star"]), False), ("CAB", str(bs["beta_star"]), True)):
                J.append(train(f"{c}_s{s}", ["--arm", "cat", "--seed", str(s), "--beta", beta] + (["--nd"] if nd else []),
                               GEN(f"{c}_s{s}"), [STAGE1, BETA], 2.1))
    # primary evaluations
    prim = [f"{c}_s{s}" for s in SEEDS for c in ("C0", "CA", "CB", "CAB")] if cat_ok else []
    for a in prim + [f"LAT40_s{s}" for s in SEEDS]:
        J.append(evalj(a, "std,p3,swap,cond,ctxuse,latency", "primary", [GEN(a)], 1.6))
        J.append(score_e3(a, "", [f(EDIR(a), "DONE_primary")]))
        J.append(score_x(a, "primary", [f(EDIR(a), "DONE_primary")]))
    gf41 = f(RNCM, "runs", "s3", "gen_GFLAT_s41", "gen.pt")
    J.append(evalj("GFLAT_s41", "std,p3,latency", "primary", [gf41], 1.4))
    J.append(score_e3("GFLAT_s41", "", [f(EDIR("GFLAT_s41"), "DONE_primary")]))
    J.append(evalj("GFLAT_s40", "p3,latency", "primary", [], 1.2))
    J.append(score_e3("GFLAT_s40", "", [f(EDIR("GFLAT_s40"), "DONE_primary")]))
    # amendment A1 (2026-12-28 03:08): the secondary G-LAT-40 trainings follow the primary 2 x 2 / G-FLAT evaluations
    for s in SEEDS:
        J.append(train(f"LAT40_s{s}", ["--arm", "lat40", "--seed", str(s)], GEN(f"LAT40_s{s}"), [STAGE1], 2.1))
    # secondary
    for a in prim:
        J.append(evalj(a, "slot,prefix,T07", "secondary", [f(EDIR(a), "DONE_primary")], 1.0))
        J.append(score_x(a, "secondary", [f(EDIR(a), "DONE_secondary")]))
    for s in SEEDS:
        J.append(evalj(f"LAT40_s{s}", "T07,prefixce", "secondary", [f(EDIR(f"LAT40_s{s}"), "DONE_primary")], 0.6))
        J.append(score_x(f"LAT40_s{s}", "secondary", [f(EDIR(f"LAT40_s{s}"), "DONE_secondary")]))
        J.append(evalj(f"GLAT_s{s}", "prefixce", "secondary", [f(EDIR(f"GLAT_s{s}"), "DONE_primary")], 0.3))
        J.append(evalj(f"DP_s{s}", "T07,p3", "secondary", [f(EDIR(f"DP_s{s}"), "DONE_primary")], 1.2))
        J.append(score_e3(f"DP_s{s}", "", [f(EDIR(f"DP_s{s}"), "DONE_secondary")]))
        J.append(score_x(f"DP_s{s}", "secondary", [f(EDIR(f"DP_s{s}"), "DONE_secondary")]))
    return J
