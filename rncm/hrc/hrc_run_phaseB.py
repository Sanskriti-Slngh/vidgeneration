"""Phase B orchestrator (PROTOCOL_HRC.md §3-§4). Refuses without runs/hrc/PHASE_B_APPROVED. Steps:
  1. profile: hrc_train --profile_steps 60 (seed 40) -> projected hours for 240k; if > PROFILE_MAX_H per seed: stop and
     report (no training) for review.
  2. train HRC_s40 and HRC_s41 CONCURRENTLY (resumable; a crashed run is restarted from its checkpoint at most twice).
  3. midpoint: as soon as a seed's gen_120k.pt exists -> eval 'mid' on it (GPU) -> score (CPU) -> when both seeds are
     scored: hrc_analyze --mid; if T1 or T2 flags at BOTH seeds -> write STOP files (runs stop at their next step).
  4. end: per seed eval items fwd2, oracle, cond, fixc, post, lik, cost (GPU) -> score (CPU); then hrc_analyze.
  Evaluations (midpoint and final) wait until results/hrc/DRYRUN_OK exists (the CPU dry run passed).
  Compute-matched baselines (hrc_baseline_cm.py) are NOT launched here: PROTOCOL_HRC.md §5 makes them conditional.
Before every GPU launch the ledger's live total must leave >= 0.25 h; the ledger itself raises at the cap.
usage: venv python rncm/hrc/hrc_run_phaseB.py [--recipe v2]   (logs: results/hrc/logs/phaseB_*.log)
--recipe v2 (corrected rerun, conditionally approved 2026-12-30; PROTOCOL_HRC.md §10): arms HRCv2_s40 / HRCv2_s41,
logs phaseB_HRCv2_*.log, status phaseB_status_HRCv2.json, analysis hrc_analysis_HRCv2[_mid].json; the v1 profile is
reused (same per-step cost); the midpoint rule, thresholds and evaluation items are unchanged.
v2 also (user 2026-12-30): training PAUSES at the midpoint (hrc_train --pause_at_midpoint, exit 7) until the midpoint
evaluation, analysis AND diagnostics (hrc_diag, steps 500, 1500, 1600, 1750, 2000, 3750) are finished; it resumes only
if the rule does not stop it. Extra preserved checkpoints / validations at 1600 and 1750."""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
PY = sys.executable
LOG = os.path.join(H.RES, "logs"); os.makedirs(LOG, exist_ok=True)
PROFILE_MAX_H = 3.0
SEEDS = H.SEEDS
STATUS = os.path.join(H.RES, "phaseB_status.json")
PREFIX, TAG, RECIPE = "HRC", "", "v1"                 # set from --recipe in main()
V2_TRAIN_ARGS = []
DIAG_STEPS = "500,1500,1600,1750,2000,3750"
DRYRUN_OK = os.path.join(H.RES, "DRYRUN_OK")          # written after dryrun_pipeline.py passes; gates every evaluation


def say(msg, **kw):
    st = json.load(open(STATUS)) if os.path.exists(STATUS) else dict(events=[])
    st["events"].append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), msg=msg, **kw)); st.update(kw)
    json.dump(st, open(STATUS, "w"), indent=1)
    print(time.strftime("%H:%M:%S"), msg, kw or "", flush=True)


def launch(name, args):
    room = H.CAP_H - H.C.ledger.live_total()
    if room < 0.25:
        say("ledger room below 0.25 h: not launching", job=name, room_h=room)
        return None
    f = open(os.path.join(LOG, f"phaseB_{TAG}{name}.log"), "a")
    return subprocess.Popen([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=H.RNCM)


def run(name, args):
    p = launch(name, args)
    return None if p is None else p.wait()


def main():
    global PREFIX, TAG, RECIPE, STATUS, V2_TRAIN_ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="v1", choices=("v1", "v2"))
    a = ap.parse_args()
    RECIPE = a.recipe
    if RECIPE != "v1":
        PREFIX, TAG = "HRCv2", "HRCv2_"
        STATUS = os.path.join(H.RES, f"phaseB_status_{PREFIX}.json")
        V2_TRAIN_ARGS = ["--pause_at_midpoint", "--extra_steps", "1600,1750"]
    import hrc_analyze as HA
    H.require_gpu_approval("Phase B orchestrator")
    # 1. profile
    pf = os.path.join(H.RUNS, "gen_HRC_profile", "profile.jsonl")
    if not os.path.exists(pf):
        rc = run("profile", [os.path.join(HERE, "hrc_train.py"), "--name", "HRC_profile", "--seed", "40", "--profile_steps", "60"])
        if rc != 0:
            return say("profile failed", rc=rc)
    prof = json.loads(open(pf).read().strip().splitlines()[-1])
    say("profile", projected_h_240k=prof["projected_h_240k"], max_mem_gb=prof["max_mem_gb"])
    if prof["projected_h_240k"] > PROFILE_MAX_H:
        return say("STOP for review: projected training time per seed exceeds PROFILE_MAX_H", limit_h=PROFILE_MAX_H)
    # 2-4.
    tr = {s: None for s in SEEDS}
    restarts = {s: 0 for s in SEEDS}
    stage = {s: "train" for s in SEEDS}               # train -> eval -> score -> done
    mid = {s: "wait" for s in SEEDS}                  # wait -> eval -> score -> done
    procs = {}
    gen = lambda s: os.path.join(H.RUNS, f"gen_{PREFIX}_s{s}")
    mid_decided = False
    while True:
        for s in SEEDS:
            if stage[s] == "train":
                if os.path.exists(os.path.join(gen(s), "gen.pt")):
                    stage[s] = "eval"; say("trained", seed=s)
                elif tr[s] is None or tr[s].poll() is not None:
                    rc = None if tr[s] is None else tr[s].returncode
                    if rc == 6:
                        stage[s] = "stopped"; say("stopped at midpoint rule", seed=s); continue
                    if rc == 7:
                        stage[s] = "midpause"; say("paused at the midpoint for the decision", seed=s); continue
                    if rc not in (None, 0):
                        restarts[s] += 1
                        if restarts[s] > 2:
                            stage[s] = "failed"; say("training failed repeatedly", seed=s, rc=rc); continue
                        say("restarting training from checkpoint", seed=s, rc=rc)
                    tr[s] = launch(f"train_s{s}", [os.path.join(HERE, "hrc_train.py"), "--name", f"{PREFIX}_s{s}", "--seed", str(s),
                                                   "--max_wall_h", "3.5", "--recipe", RECIPE] + V2_TRAIN_ARGS)
            # midpoint chain
            g120 = os.path.join(gen(s), "gen_120k.pt")
            if mid[s] == "wait" and os.path.exists(g120) and os.path.exists(DRYRUN_OK):
                procs[("mid", s)] = launch(f"mid_s{s}", [os.path.join(HERE, "hrc_eval.py"), "gen", "--arm", f"{PREFIX}_s{s}_mid", "--ckpt", g120, "--items", "mid"])
                mid[s] = "eval"
            elif mid[s] == "eval" and procs[("mid", s)].poll() is not None:
                procs[("mids", s)] = launch(f"midscore_s{s}", [os.path.join(HERE, "hrc_eval.py"), "score", "--arm", f"{PREFIX}_s{s}_mid"])
                mid[s] = "score"
            elif mid[s] == "score" and procs[("mids", s)].poll() is not None:
                mid[s] = "done"
            # end chain
            if stage[s] == "eval" and ("ev", s) not in procs and not os.path.exists(DRYRUN_OK):
                pass                                                   # evaluation waits for the CPU dry run to pass
            elif stage[s] == "eval" and ("ev", s) not in procs:
                procs[("ev", s)] = launch(f"eval_s{s}", [os.path.join(HERE, "hrc_eval.py"), "gen", "--arm", f"{PREFIX}_s{s}"])
            elif stage[s] == "eval" and procs[("ev", s)].poll() is not None:
                procs[("sc", s)] = launch(f"score_s{s}", [os.path.join(HERE, "hrc_eval.py"), "score", "--arm", f"{PREFIX}_s{s}"])
                stage[s] = "score"
            elif stage[s] == "score" and procs[("sc", s)].poll() is not None:
                stage[s] = "done"; say("evaluated", seed=s)
        if not mid_decided and all(mid[s] == "done" for s in SEEDS):
            run("analyze_mid", [os.path.join(HERE, "hrc_analyze.py"), "--mid", "--prefix", PREFIX])
            r = json.load(open(os.path.join(H.RES, HA.analysis_name(PREFIX, True))))
            mid_decided = True
            say("midpoint analysis", midpoint_stop=r["midpoint_stop"])
            if RECIPE != "v1":                                         # diagnostics finish before training resumes
                for s in SEEDS:
                    run(f"diag_s{s}", [os.path.join(HERE, "hrc_diag.py"), "--arm", f"{PREFIX}_s{s}", "--recipe", RECIPE, "--steps", DIAG_STEPS])
                say("midpoint diagnostics written", files=[f"results/hrc/diag/{PREFIX}_s{s}_diag.json" for s in SEEDS])
            if r["midpoint_stop"]:
                for s in SEEDS:
                    open(os.path.join(gen(s), "STOP"), "w").write("midpoint stop rule (T1/T2 at both seeds)")
                    if stage[s] == "midpause":
                        stage[s] = "stopped"; say("stopped at midpoint rule (paused run not resumed)", seed=s)
            else:
                for s in SEEDS:
                    if stage[s] == "midpause":
                        stage[s], tr[s] = "train", None; say("midpoint passed: resuming training", seed=s)
        if any(stage[s] == "failed" for s in SEEDS) and all(stage[s] in ("done", "stopped", "failed", "midpause") for s in SEEDS) \
                and not mid_decided:
            say("a seed failed before the midpoint decision: stopping for review", stages=dict(stage)); break
        if all(stage[s] in ("done", "stopped", "failed") for s in SEEDS) and (mid_decided or any(stage[s] == "failed" for s in SEEDS)):
            break
        time.sleep(30)
    if all(stage[s] == "done" for s in SEEDS):
        run("analyze", [os.path.join(HERE, "hrc_analyze.py"), "--prefix", PREFIX])
        say("Phase B complete", verdicts=json.load(open(os.path.join(H.RES, HA.analysis_name(PREFIX, False))))["verdicts"])
    else:
        say("Phase B ended without full evaluation", stages=stage)


if __name__ == "__main__":
    main()
