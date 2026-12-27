"""Study 3 job list (12 h tier: S3-0 smokes, S3-1, S3-2), in launch-priority order (review 2: independent replication
and the two-seed G-HIER / G-LAT / G-NOISE comparisons first). Fields as study2/s2_jobs.py."""
import os

RNCM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R3 = os.path.join(RNCM, "runs", "s3")
f = os.path.join
S2GEN = dict(A_ovr=f(RNCM, "runs", "s2", "gen_A_ovr", "gen.pt"), A_ref240=f(RNCM, "runs", "s2", "gen_A_ref240", "gen.pt"))
SMOKE_OK = f(R3, "smoke", "SMOKES_PASSED")          # all parts + G7 + analysis smoke: required by every evaluation
SMOKE_PART = {p: f(R3, "smoke", f"DONE_{p}") for p in ("resume", "arms", "readout")}
TRAIN_OK = [SMOKE_PART["resume"], SMOKE_PART["arms"]]   # training needs resume equivalence and the arm smokes only


def tok_done(name):
    return {"A": f(RNCM, "runs", "s1", "tok_A", "tok.pt"), "A_ovr": f(RNCM, "runs", "s2", "tok_A_ovr", "tok.pt")}.get(name, f(R3, f"tok_{name}", "tok.pt"))


def tok_job(name, arm, seed):
    return dict(name=f"tok_{name}", kind="gpu", args=["study3/train_tok3.py", "--arm", arm, "--seed", str(seed), "--out", f(R3, f"tok_{name}"),
                                                       "--label", f"S3 {name}", "--max_wall_h", "3.8"],
                done=tok_done(name), deps=[SMOKE_PART["resume"]], wall_h=4.0, mem_gb=4.0)


# generator name -> (arm, tokenizer, seed, extra args)
GENS = dict(
    GNOISE_s40=("noise", "A_ovr", 40, []), GNOISE_s41=("noise", "A_ovr", 41, []),
    GHIER_s41=("hier", "A_ovr", 41, []),                    # = S3-1's A_ovr generator-seed replicate
    GLAT_s40=("lat", "A_ovr", 40, []), GLAT_s41=("lat", "A_ovr", 41, []),
    Aref_s41=("hier", "A", 41, []),                         # S3-1: A tokenizer seed 0, generator seed 41
    A_s1=("hier", "A_s1", 41, []), A_ovr_s1=("hier", "A_ovr_s1", 41, []),   # S3-1: tokenizer seed 1 + generator seed 41
    GNAIVE_s40=("naive", "A_ovr", 40, []), GMASK_s40=("mask", "A_ovr", 40, []), GFLAT_s40=("flat", "A_ovr", 40, []),
    GNOISE_EC_s40=("noise", "A_ovr", 40, ["--videos", "102857"]),   # equal-compute G-NOISE (lowest priority)
)
WALL = dict(noise=3.8, lat=2.1, naive=2.1)       # job wall limits (h); training exits cleanly at wall - 0.2


def gen_path(name):
    if name == "GHIER_s40":
        return S2GEN["A_ovr"]
    if name == "Aref_s40":
        return S2GEN["A_ref240"]
    return f(R3, f"gen_{name}", "gen.pt")


def gen_job(name):
    arm, tok, seed, extra = GENS[name]
    w = WALL.get(arm, 1.9)
    return dict(name=f"gen_{name}", kind="gpu", args=["study3/train_gen3.py", "--arm", arm, "--tok", tok, "--name", name, "--seed", str(seed),
                                                       "--max_wall_h", str(w - 0.2)] + extra,
                done=gen_path(name), deps=[tok_done(tok)] + TRAIN_OK, wall_h=w, mem_gb=7.2)


EVAL = dict(  # name -> (arm, tokenizer, parts)
    GHIER_s40=("hier", "A_ovr", "std,p3"), GHIER_s41=("hier", "A_ovr", "std,p3"),
    GLAT_s40=("lat", "A_ovr", "std,p3"), GLAT_s41=("lat", "A_ovr", "std,p3"),
    GNOISE_s40=("noise", "A_ovr", "std,p3"), GNOISE_s41=("noise", "A_ovr", "std,p3"),
    GNAIVE_s40=("naive", "A_ovr", "std,p3"), GMASK_s40=("mask", "A_ovr", "std,p3"), GFLAT_s40=("flat", "A_ovr", "std,p3"),
    Aref_s40=("hier", "A", "std"), Aref_s41=("hier", "A", "std"), A_s1=("hier", "A_s1", "std"), A_ovr_s1=("hier", "A_ovr_s1", "std"),
    GNOISE_EC_s40=("noise", "A_ovr", "std,p3"),
)


def eval_jobs(name, parts=None, marker=""):
    arm, tok, p0 = EVAL[name]
    parts = parts or p0
    g = gen_path(name)
    d = f(R3, "eval", name)
    wall = 1.2 if "p3" in parts else 0.6
    mk = ["--marker", marker] if marker else []
    sfx = marker.replace("_", "-") if marker else ""
    return [dict(name=f"eval_{name}{sfx}", kind="gpu", args=["study3/eval3.py", "gen", "--name", name, "--arm", arm, "--tok", tok, "--gen", g, "--parts", parts] + mk,
                 done=f(d, "DONE_gen" + marker), deps=[g, SMOKE_OK], wall_h=wall, mem_gb=8.4),
            dict(name=f"score_{name}{sfx}", kind="cpu", args=["study3/eval3.py", "score", "--name", name] + mk, done=f(d, "DONE_score" + marker),
                 deps=[f(d, "DONE_gen" + marker)], wall_h=6.0, restarts=3000)]


# S3-1 hold (2026-12-26, user decision after STOP_REPORT_S3.md, option D): while this file exists only S3-1 jobs are
# listed (replication generators and their standard evaluations; GHIER_s41 std only, with its own markers). S3-2
# training (G-NOISE, G-LAT, G-NAIVE, G-MASK, G-FLAT) and every Phase 3 evaluation are paused until the amendment is
# reviewed. Remove the file only on the user's approval.
HOLD = f(R3, "HOLD_S3_2")


def s31_jobs():
    J = [tok_job("A_s1", "A", 1), tok_job("A_ovr_s1", "A_ovr", 1)]
    J += [gen_job("GHIER_s41"), gen_job("A_s1"), gen_job("A_ovr_s1"), gen_job("Aref_s41")]
    J += eval_jobs("GHIER_s41", parts="std", marker="_std")
    for n in ("Aref_s40", "Aref_s41", "A_s1", "A_ovr_s1"):
        J += eval_jobs(n)
    return J


# Amendment S3-A (APPROVED 2026-12-26, revision 2; study3/AMENDMENT_S3A.md). Active only when runs/s3/S3A_APPROVED
# exists (created on the user's approval) and HOLD_S3_2 has been removed. Phase 3 items on the fresh pool dev3t (outputs <name>__dev3t);
# standard dev2 metrics for the new arms in the same evaluation. Priority: the two-seed G-HIER / G-LAT / G-NOISE
# comparison; single-seed exploratory arms last, only if the projected budget allows.
S3A = f(R3, "S3A_APPROVED")


def eval3t(name, parts="std,p3"):
    arm, tok, _ = EVAL[name]
    g = gen_path(name)
    d = f(R3, "eval", f"{name}__dev3t")
    return [dict(name=f"evalT_{name}", kind="gpu", args=["study3/eval3.py", "gen", "--name", name, "--arm", arm, "--tok", tok, "--gen", g,
                                                          "--parts", parts, "--pool", "dev3t"],
                 done=f(d, "DONE_gen"), deps=[g, SMOKE_OK, S3A], wall_h=1.2, mem_gb=8.4),
            dict(name=f"scoreT_{name}", kind="cpu", args=["study3/eval3.py", "score", "--name", name, "--pool", "dev3t"],
                 done=f(d, "DONE_score"), deps=[f(d, "DONE_gen")], wall_h=6.0, restarts=3000)]


def s3a_jobs():
    J = s31_jobs()
    J += [gen_job("GNOISE_s41"), gen_job("GNOISE_s40"), gen_job("GLAT_s40"), gen_job("GLAT_s41")]
    J += eval3t("GHIER_s41", "p3") + eval3t("GHIER_s40", "p3")        # their dev2 std metrics exist already
    for n in ("GLAT_s40", "GNOISE_s40", "GLAT_s41", "GNOISE_s41"):
        J += eval3t(n)
    for n in ("GNAIVE_s40", "GMASK_s40", "GFLAT_s40"):
        J += [dict(gen_job(n), low_priority=True)] + [dict(j, low_priority=True) for j in eval3t(n)]
    J += f1_jobs()
    return J


# Study 3 follow-up F1 (exploratory; study3/followup/PROTOCOL_F1.md): frozen G-LAT checkpoints, no training. Listed
# after every approved S3-2 job (those keep priority), launched only once the protocol is committed (F1_OK), under the
# same guards (MAX_GPU, projected budget, memory check, hard stop). Priority: reproduction -> std (C2..C4 x 2 seeds) ->
# Phase 3 branch-B diagnostic (only if BRANCH_B) -> reduced dev3t trajectory items (only once Phase 3 is settled).
FU = f(R3, "followup", "f1")
F1_OK = f(R3, "followup", "F1_PROTOCOL_COMMITTED")
F1_PY = "study3/followup/lat_factorial.py"


def f1_jobs():
    if not os.path.exists(F1_OK):
        return []
    J, std_scores, p3_scores = [], [], []
    for s in (40, 41):
        rp = f(FU, f"GLAT_s{s}_repro", "DONE")
        J.append(dict(name=f"f1_repro_s{s}", kind="gpu", args=[F1_PY, "repro", "--seed", str(s)], done=rp, deps=[F1_OK],
                      wall_h=0.25, mem_gb=8.4))
    for s in (40, 41):
        for c in (2, 3, 4):
            d = f(FU, f"GLAT_s{s}_C{c}")
            J.append(dict(name=f"f1_std_s{s}_C{c}", kind="gpu", args=[F1_PY, "std", "--seed", str(s), "--cond", str(c)],
                          done=f(d, "DONE_gen"), deps=[f(FU, f"GLAT_s{s}_repro", "DONE")], wall_h=0.4, mem_gb=8.4))
            J.append(dict(name=f"f1_scorestd_s{s}_C{c}", kind="cpu", args=[F1_PY, "score", "--dir", f"GLAT_s{s}_C{c}", "--marker", "_std"],
                          done=f(d, "DONE_score_std"), deps=[f(d, "DONE_gen")], wall_h=2.0, restarts=50))
            std_scores.append(f(d, "DONE_score_std"))
    J.append(dict(name="f1_analyze_std", kind="cpu", args=["study3/followup/lat_factorial_analyze.py", "--mark", f(FU, "ANALYZED_std")],
                  done=f(FU, "ANALYZED_std"), deps=std_scores, wall_h=1.0, restarts=3))
    settled = os.path.exists(f(FU, "BRANCH_A"))
    if os.path.exists(f(FU, "BRANCH_B")):
        oracle_scores = []
        for s in (40, 41):
            J.append(dict(name=f"f1_oracle_s{s}", kind="gpu", args=[F1_PY, "oracle", "--seed", str(s)],
                          done=f(FU, f"GLAT_s{s}_ORACLE", "DONE_oracle"), deps=[f(FU, "ANALYZED_std")], wall_h=0.4, mem_gb=8.4))
            for t in ("ORACLE", "SHUF"):
                d = f(FU, f"GLAT_s{s}_{t}")
                J.append(dict(name=f"f1_score_s{s}_{t}", kind="cpu", args=[F1_PY, "score", "--dir", f"GLAT_s{s}_{t}"],
                              done=f(d, "DONE_score"), deps=[f(FU, f"GLAT_s{s}_ORACLE", "DONE_oracle")], wall_h=2.0, restarts=50))
                oracle_scores.append(f(d, "DONE_score"))
        settled = all(os.path.exists(x) for x in oracle_scores)
    if settled:
        for s in (40, 41):
            for c in (2, 3, 4):
                d = f(FU, f"GLAT_s{s}_C{c}")
                J.append(dict(name=f"f1_p3_s{s}_C{c}", kind="gpu", args=[F1_PY, "p3", "--seed", str(s), "--cond", str(c)],
                              done=f(d, "DONE_p3"), deps=[f(d, "DONE_score_std")], wall_h=0.4, mem_gb=8.4))
                J.append(dict(name=f"f1_scorep3_s{s}_C{c}", kind="cpu", args=[F1_PY, "score", "--dir", f"GLAT_s{s}_C{c}"],
                              done=f(d, "DONE_score"), deps=[f(d, "DONE_p3")], wall_h=2.0, restarts=50))
                p3_scores.append(f(d, "DONE_score"))
        J.append(dict(name="f1_analyze_final", kind="cpu", args=["study3/followup/lat_factorial_analyze.py", "--mark", f(FU, "ANALYZED_final")],
                      done=f(FU, "ANALYZED_final"), deps=p3_scores, wall_h=1.0, restarts=3))
    return J


def jobs():
    if os.path.exists(HOLD):
        return s31_jobs()
    if os.path.exists(S3A):
        return s3a_jobs()
    J = []
    J += [dict(name="smoke_resume", kind="gpu", args=["study3/smoke3.py", "resume"], done=SMOKE_PART["resume"], deps=[], wall_h=1.0, mem_gb=7.2),
          dict(name="smoke_arms", kind="gpu", args=["study3/smoke3.py", "arms"], done=SMOKE_PART["arms"], deps=[], wall_h=1.0, mem_gb=8.4),
          dict(name="smoke_readout", kind="gpu", args=["study3/smoke3.py", "readout"], done=SMOKE_PART["readout"], deps=[], wall_h=1.0, mem_gb=8.4),
          dict(name="smoke_final", kind="cpu", args=["study3/smoke3.py", "final"], done=SMOKE_OK, deps=list(SMOKE_PART.values()), wall_h=0.5)]
    # S3-1 tokenizers (critical path) and the long G-NOISE runs first
    J += [tok_job("A_s1", "A", 1), tok_job("A_ovr_s1", "A_ovr", 1), gen_job("GNOISE_s40")]
    # the frozen Study 2 generator (G-HIER s40) is evaluated first: it exercises the full Phase 3 pipeline on a trained
    # model early (priority change 2026-12-26 16:50, after S3-0, before any Phase 3 output)
    J += eval_jobs("GHIER_s40")
    J += [gen_job("GHIER_s41"), gen_job("GNOISE_s41"), gen_job("GLAT_s40"), gen_job("GLAT_s41")]
    # evaluations of finished generators are cheap and unblock analysis: high priority once their deps exist
    for n in ("GHIER_s41", "GLAT_s40", "GLAT_s41", "GNOISE_s40", "GNOISE_s41"):
        J += eval_jobs(n)
    J += [gen_job("Aref_s41"), gen_job("A_s1"), gen_job("A_ovr_s1")]
    for n in ("Aref_s40", "Aref_s41", "A_s1", "A_ovr_s1"):
        J += eval_jobs(n)
    J += [gen_job("GNAIVE_s40"), gen_job("GMASK_s40"), gen_job("GFLAT_s40")]
    for n in ("GNAIVE_s40", "GMASK_s40", "GFLAT_s40"):
        J += eval_jobs(n)
    # lowest priority: equal-compute G-NOISE, only while the live total is below LOW_PRIORITY_H (s3_sched.py)
    J += [dict(gen_job("GNOISE_EC_s40"), low_priority=True)] + [dict(j, low_priority=True) for j in eval_jobs("GNOISE_EC_s40")]
    return J
