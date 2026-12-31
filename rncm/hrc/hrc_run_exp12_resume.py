"""Resume of the PROTOCOL_HRC.md §12 E2 evaluation chains after a device-level fault.
At 2026-12-31 01:15:31 every CUDA process of this project failed at the same instant with
"CUDA error: unknown error" (results/hrc/logs/exp12_e2_at7059_s40.log, exp12_e2_final_s41.log,
exp12_train_GFLATardm_s4*.log). The E1 trainers resumed from ckpt.pt as planned (hrc_run_exp12.Trainer) and
finished; the two E2 chains stopped. This script re-runs the SAME E2 chain steps with the SAME arguments as
hrc_run_exp12.main(); hrc_eval.py skips every item whose output already exists, so completed work is not redone.
E1 (complete) is not touched. Then hrc_analyze_exp12.py is re-run. No scientific setting is changed.
usage: venv python rncm/hrc/hrc_run_exp12_resume.py"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
import hrc_run_exp12 as O  # noqa: E402


def main():
    H.require_gpu_approval("§12 experiments (resume after CUDA fault)")
    H.require_experiment_approval(f"{O.E2}_s{O.SEEDS[0]}")
    gen = lambda arm: os.path.join(H.RUNS, f"gen_{arm}")
    E = lambda *a: [os.path.join(HERE, "hrc_eval.py")] + list(a)
    E2 = O.E2
    probe = lambda s, sub, ck, extra=(): [os.path.join(HERE, "hrc_probe_v2.py"), "--post_dir", os.path.join(H.RUNS, "eval", f"{E2}_s{s}{sub}"),
                                          "--ckpt", os.path.join(gen(f"{E2}_s{s}"), ck), "--out",
                                          os.path.join(H.RES, "probes", f"{E2}_s{s}{sub or '_final'}.json"),
                                          "--label", f"E2 {sub or 'final'}"] + list(extra)
    O.say("§12 resume: re-running E2 chains after the 01:15:31 CUDA fault (completed items are skipped)")
    e2 = {s: O.Chain(f"e2_s{s}", [
        (f"e2_final_s{s}", E("gen", "--arm", f"{E2}_s{s}", "--items", O.FINAL_ITEMS), True),
        (f"e2_at7059_s{s}", E("gen", "--arm", f"{E2}_s{s}_at7059", "--ckpt", os.path.join(gen(f"{E2}_s{s}"), "gen_step07059.pt"),
                              "--items", O.MID_ITEMS), True),
        (f"e2_at3750_s{s}", E("gen", "--arm", f"{E2}_s{s}_at3750", "--ckpt", os.path.join(gen(f"{E2}_s{s}"), "gen_step03750.pt"),
                              "--items", "post"), True),
        (f"e2_score_s{s}", E("score", "--arm", f"{E2}_s{s}"), False),
        (f"e2_score7059_s{s}", E("score", "--arm", f"{E2}_s{s}_at7059"), False),
        (f"e2_diag_s{s}", [os.path.join(HERE, "hrc_diag.py"), "--arm", f"{E2}_s{s}", "--recipe", "v2", "--steps", O.DIAG_STEPS], False),
        (f"e2_probe_final_s{s}", probe(s, "", "gen.pt"), False),
        (f"e2_probe7059_s{s}", probe(s, "_at7059", "gen_step07059.pt", ["--skip_sampled"]), False),
        (f"e2_probe3750_s{s}", probe(s, "_at3750", "gen_step03750.pt", ["--skip_sampled"]), False)]) for s in O.SEEDS}
    while True:
        for c in e2.values():
            c.poll()
        if all(c.done or c.failed for c in e2.values()):
            break
        time.sleep(30)
    ok = all(c.done for c in e2.values())
    O.say("§12 resume: E2 chains finished" if ok else "§12 resume: E2 chains ended with failures",
          failed={c.name: c.failed for c in e2.values() if c.failed})
    rc = O.launch("analyze", [os.path.join(HERE, "hrc_analyze_exp12.py")], gpu=False).wait()
    O.say("analysis written" if rc == 0 else "analysis failed", rc=rc)


if __name__ == "__main__":
    main()
