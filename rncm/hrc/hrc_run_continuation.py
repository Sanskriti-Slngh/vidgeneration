"""EXPLORATORY continuation of HRCv2 (user amendment 2026-12-30; PROTOCOL_HRC.md §11). Post hoc: the preregistered
midpoint rule stopped HRCv2 at both seeds (T2) and that failure stands; everything here is labelled exploratory.
Refuses without runs/hrc/PHASE_B_APPROVED and runs/hrc/CONTINUATION_HRCv2_APPROVED.
  1. train: HRCv2_s40 / HRCv2_s41 resume from their step-3,750 ckpt.pt to 7,500 (hrc_train --exploratory_continuation,
     same recipe v2, same schedule; restarted from the checkpoint at most twice). Concurrently, evaluation-only GPU work:
       a. baselines at step 3,750: hrc_baseline_mid --repro (reproduces the existing final fwd2 samples), then the four
          gen_120k.pt checkpoints under the fwd2 protocol (arms <B>_s<seed>_at3750)
       b. HRC at step 3,750: fwd2 + oracle with gen_120k.pt (arms HRCv2x_s<seed>_at3750)
       c. learning curves (curve2) of the checkpoints that already exist (arm HRCv2x_s<seed>)
     each followed by its CPU scoring.
  2. per seed when gen.pt exists: eval HRCv2x_s<seed> items fwd2, oracle, cond, fixc, post, lik, cost, visual, curve2
     (the remaining checkpoints), passes8 (diagnostic) -> score (CPU) -> hrc_diag steps 4000..7500 (CPU, written to
     results/hrc/diag/HRCv2x_s<seed>_diag.json; the midpoint diagnostics are not touched).
  3. hrc_analyze --prefix HRCv2x -> results/hrc/hrc_analysis_HRCv2x.json.
Before every GPU launch the ledger's live total must leave >= 0.25 h; the ledger itself raises at the cap (8.0).
Status: results/hrc/phaseB_status_HRCv2x.json; logs results/hrc/logs/cont_*.log.
usage: venv python rncm/hrc/hrc_run_continuation.py"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
PY = sys.executable
LOG = os.path.join(H.RES, "logs"); os.makedirs(LOG, exist_ok=True)
PREFIX, RUN_PREFIX = "HRCv2x", "HRCv2"
STATUS = os.path.join(H.RES, f"phaseB_status_{PREFIX}.json")
SEEDS = H.SEEDS
FINAL_ITEMS = "fwd2,oracle,cond,fixc,post,lik,cost,visual,curve2,passes8"
DIAG_STEPS = "4000,4500,5000,5500,6000,6500,7000,7500"


def say(msg, **kw):
    st = json.load(open(STATUS)) if os.path.exists(STATUS) else dict(events=[], label=H.CONTINUATIONS[PREFIX]["label"])
    st["events"].append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), msg=msg, **kw)); st.update(kw)
    json.dump(st, open(STATUS, "w"), indent=1)
    print(time.strftime("%H:%M:%S"), msg, kw or "", flush=True)


def launch(name, args, gpu=True):
    if gpu:
        room = H.CAP_H - H.C.ledger.live_total()
        if room < 0.25:
            say("ledger room below 0.25 h: not launching", job=name, room_h=room)
            return None
    f = open(os.path.join(LOG, f"cont_{name}.log"), "a")
    return subprocess.Popen([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=H.RNCM)


class Chain:
    """a sequence of commands run one after another in the background; .done / .failed."""
    def __init__(self, name, steps):
        self.name, self.steps, self.p, self.i, self.failed = name, steps, None, -1, None

    def poll(self):
        if self.failed is not None or self.i >= len(self.steps):
            return
        if self.p is not None and self.p.poll() is None:
            return
        if self.p is not None and self.p.returncode != 0:
            self.failed = (self.steps[self.i][0], self.p.returncode)
            say("step failed", chain=self.name, step=self.steps[self.i][0], rc=self.p.returncode)
            return
        self.i += 1
        if self.i < len(self.steps):
            nm, args, gpu = self.steps[self.i]
            self.p = launch(nm, args, gpu)
            if self.p is None:
                self.failed = (nm, "ledger")

    @property
    def done(self):
        return self.failed is None and self.i >= len(self.steps)


def main():
    H.require_gpu_approval("exploratory continuation")
    H.require_continuation_approval(f"{PREFIX}_s{SEEDS[0]}")
    mp = os.path.join(H.RES, "hrc_analysis_HRCv2_mid.json")
    assert json.load(open(mp))["midpoint_stop"] is True                  # the preregistered verdict this continuation follows
    E = lambda *a: [os.path.join(HERE, "hrc_eval.py")] + list(a)
    gen = lambda s: os.path.join(H.RUNS, f"gen_{RUN_PREFIX}_s{s}")
    say("exploratory continuation started", original_midpoint_stop=True)
    tr = {s: None for s in SEEDS}
    restarts = {s: 0 for s in SEEDS}
    stage = {s: "train" for s in SEEDS}
    pre = Chain("pre", [("baseline_repro", [os.path.join(HERE, "hrc_baseline_mid.py"), "--repro"], True),
                        ("baseline_at3750", [os.path.join(HERE, "hrc_baseline_mid.py")], True)]
                + [(f"hrc_at3750_s{s}", E("gen", "--arm", f"{PREFIX}_s{s}_at3750", "--ckpt", os.path.join(gen(s), "gen_120k.pt"),
                                          "--items", "fwd2,oracle"), True) for s in SEEDS]
                + [(f"curve2_early_s{s}", E("gen", "--arm", f"{PREFIX}_s{s}", "--ckpt", os.path.join(gen(s), "gen_120k.pt"),
                                            "--items", "curve2"), True) for s in SEEDS])
    pre_score = Chain("pre_score", [(f"score_{b}_s{s}_at3750", E("score", "--arm", f"{b}_s{s}_at3750"), False)
                                    for b in ("GFLAT", "GHIER") for s in SEEDS]
                      + [(f"score_{PREFIX}_s{s}_at3750", E("score", "--arm", f"{PREFIX}_s{s}_at3750"), False) for s in SEEDS])
    pre_score_started = False
    final = {}
    while True:
        for s in SEEDS:
            if stage[s] == "train":
                if os.path.exists(os.path.join(gen(s), "gen.pt")):
                    stage[s] = "eval"; say("trained to 7,500", seed=s)
                elif tr[s] is None or tr[s].poll() is not None:
                    rc = None if tr[s] is None else tr[s].returncode
                    if rc not in (None, 0):
                        restarts[s] += 1
                        if restarts[s] > 2:
                            stage[s] = "failed"; say("training failed repeatedly", seed=s, rc=rc); continue
                        say("restarting training from checkpoint", seed=s, rc=rc)
                    tr[s] = launch(f"train_s{s}", [os.path.join(HERE, "hrc_train.py"), "--name", f"{RUN_PREFIX}_s{s}", "--seed", str(s),
                                                   "--max_wall_h", "3.5", "--recipe", "v2", "--exploratory_continuation"])
                    if tr[s] is None:
                        stage[s] = "failed"
            if stage[s] == "eval" and pre.i >= 1 and s not in final:      # after the baseline repro has used the GPU
                final[s] = Chain(f"final_s{s}", [
                    (f"eval_s{s}", E("gen", "--arm", f"{PREFIX}_s{s}", "--items", FINAL_ITEMS), True),
                    (f"score_s{s}", E("score", "--arm", f"{PREFIX}_s{s}"), False),
                    (f"diag_s{s}", [os.path.join(HERE, "hrc_diag.py"), "--arm", f"{RUN_PREFIX}_s{s}", "--recipe", "v2",
                                    "--steps", DIAG_STEPS, "--out_name", f"{PREFIX}_s{s}"], False)])
                stage[s] = "final"
            if stage[s] == "final":
                final[s].poll()
                if final[s].done:
                    stage[s] = "done"; say("evaluated", seed=s)
                elif final[s].failed:
                    stage[s] = "failed"
        pre.poll()
        if pre.done and not pre_score_started:
            pre_score_started = True
            say("step-3,750 comparison and early curves generated")
        if pre_score_started:
            pre_score.poll()
        if all(stage[s] in ("done", "failed") for s in SEEDS) and (pre_score.done or pre_score.failed or pre.failed):
            break
        time.sleep(30)
    if all(stage[s] == "done" for s in SEEDS):
        p = launch("analyze", [os.path.join(HERE, "hrc_analyze.py"), "--prefix", PREFIX], gpu=False)
        rc = p.wait()
        if rc == 0:
            r = json.load(open(os.path.join(H.RES, f"hrc_analysis_{PREFIX}.json")))
            say("exploratory continuation complete", answers=r["answers_exploratory"])
        else:
            say("analysis failed", rc=rc)
    else:
        say("exploratory continuation ended without full evaluation", stages=stage,
            pre_failed=pre.failed, pre_score_failed=pre_score.failed)


if __name__ == "__main__":
    main()
