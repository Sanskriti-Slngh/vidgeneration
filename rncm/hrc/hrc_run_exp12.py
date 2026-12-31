"""PROTOCOL_HRC.md §12 orchestrator (EXPLORATORY follow-ups E2 and E1; user approval 2026-12-30, cap 16 union GPU-h).
E2 training (HRCe2_s40 / s41, 14,118 steps) is launched separately (results/hrc/logs/e2_train_s<seed>.log) and is only
WAITED FOR here (never relaunched). Then:
  1. E1 training: GFLATardm_s40 / s41 concurrently (hrc_train_flat_ardm.py; restarted from ckpt.pt at most twice).
  2. alongside, per seed, E2 evaluation (GPU), then CPU work:
       HRCe2_s<seed>        gen.pt          fwd2, oracle, cond, fixc, post, lik, cost, visual, curve2 (every checkpoint)
       HRCe2_s<seed>_at7059 gen_step07059   fwd2, oracle, cond, fixc, post, lik   (exposure-matched to baselines @3,750)
       HRCe2_s<seed>_at3750 gen_step03750   post
       score (CPU) each; hrc_diag at 1500,3750,7059,7500,10000,12500,14118 (CPU); probes v2 at 3,750 / 7,059 / final (CPU)
  3. after E1 training, per seed: hrc_flat_eval --what final,at3750,curve (GPU), then score (CPU).
  4. hrc_analyze_exp12.py -> results/hrc/exp12_analysis.json.
Before every GPU launch the ledger's live total must leave >= 0.25 h; the ledger itself raises at the cap.
Status: results/hrc/status_exp12.json; logs results/hrc/logs/exp12_*.log.
usage: venv python rncm/hrc/hrc_run_exp12.py"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
PY = sys.executable
LOG = os.path.join(H.RES, "logs"); os.makedirs(LOG, exist_ok=True)
STATUS = os.path.join(H.RES, "status_exp12.json")
SEEDS = H.SEEDS
E2, E1 = "HRCe2", "GFLATardm"
FINAL_ITEMS = "fwd2,oracle,cond,fixc,post,lik,cost,visual,curve2"
MID_ITEMS = "fwd2,oracle,cond,fixc,post,lik"
DIAG_STEPS = "1500,3750,7059,7500,10000,12500,14118"


def say(msg, **kw):
    st = json.load(open(STATUS)) if os.path.exists(STATUS) else dict(events=[], protocol="PROTOCOL_HRC.md §12")
    st["events"].append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), msg=msg, **kw)); st.update(kw)
    json.dump(st, open(STATUS, "w"), indent=1, default=str)
    print(time.strftime("%H:%M:%S"), msg, kw or "", flush=True)


def launch(name, args, gpu=True):
    if gpu:
        room = H.CAP_H - H.C.ledger.live_total()
        if room < 0.25:
            say("ledger room below 0.25 h: not launching", job=name, room_h=room)
            return None
    f = open(os.path.join(LOG, f"exp12_{name}.log"), "a")
    flags = 0 if gpu else getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)   # CPU work must not slow GPU training
    return subprocess.Popen([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=H.RNCM, creationflags=flags)


class Chain:
    """commands run one after another in the background; .done / .failed."""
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
            say("launch", chain=self.name, step=nm)
            self.p = launch(nm, args, gpu)
            if self.p is None:
                self.failed = (nm, "ledger")

    @property
    def done(self):
        return self.failed is None and self.i >= len(self.steps)


class Trainer:
    """one training run, restarted from its checkpoint at most twice; done when gen.pt exists."""
    def __init__(self, name, args, gen_pt):
        self.name, self.args, self.gen_pt, self.p, self.restarts, self.failed = name, args, gen_pt, None, 0, False

    def poll(self):
        if self.failed or os.path.exists(self.gen_pt):
            return
        if self.p is not None and self.p.poll() is None:
            return
        if self.p is not None:
            self.restarts += 1
            if self.restarts > 2:
                self.failed = True; say("training failed repeatedly", run=self.name, rc=self.p.returncode); return
            say("restarting training from checkpoint", run=self.name, rc=self.p.returncode)
        self.p = launch(f"train_{self.name}", self.args)
        if self.p is None:
            self.failed = True

    @property
    def done(self):
        return os.path.exists(self.gen_pt)


def main():
    H.require_gpu_approval("§12 experiments")
    H.require_experiment_approval(f"{E2}_s{SEEDS[0]}")
    gen = lambda arm: os.path.join(H.RUNS, f"gen_{arm}")
    E = lambda *a: [os.path.join(HERE, "hrc_eval.py")] + list(a)
    probe = lambda s, sub, ck, extra=(): [os.path.join(HERE, "hrc_probe_v2.py"), "--post_dir", os.path.join(H.RUNS, "eval", f"{E2}_s{s}{sub}"),
                                          "--ckpt", os.path.join(gen(f"{E2}_s{s}"), ck), "--out",
                                          os.path.join(H.RES, "probes", f"{E2}_s{s}{sub or '_final'}.json"),
                                          "--label", f"E2 {sub or 'final'}"] + list(extra)
    say("§12 orchestrator started (E2 training already running; waited for)")
    while not all(os.path.exists(os.path.join(gen(f"{E2}_s{s}"), "gen.pt")) for s in SEEDS):
        time.sleep(60)
    say("E2 trained (14,118 steps) at both seeds")
    e1 = {s: Trainer(f"{E1}_s{s}", [os.path.join(HERE, "hrc_train_flat_ardm.py"), "--name", f"{E1}_s{s}", "--seed", str(s),
                                    "--max_wall_h", "4"], os.path.join(gen(f"{E1}_s{s}"), "gen.pt")) for s in SEEDS}
    e2 = {s: Chain(f"e2_s{s}", [
        (f"e2_final_s{s}", E("gen", "--arm", f"{E2}_s{s}", "--items", FINAL_ITEMS), True),
        (f"e2_at7059_s{s}", E("gen", "--arm", f"{E2}_s{s}_at7059", "--ckpt", os.path.join(gen(f"{E2}_s{s}"), "gen_step07059.pt"),
                              "--items", MID_ITEMS), True),
        (f"e2_at3750_s{s}", E("gen", "--arm", f"{E2}_s{s}_at3750", "--ckpt", os.path.join(gen(f"{E2}_s{s}"), "gen_step03750.pt"),
                              "--items", "post"), True),
        (f"e2_score_s{s}", E("score", "--arm", f"{E2}_s{s}"), False),
        (f"e2_score7059_s{s}", E("score", "--arm", f"{E2}_s{s}_at7059"), False),
        (f"e2_diag_s{s}", [os.path.join(HERE, "hrc_diag.py"), "--arm", f"{E2}_s{s}", "--recipe", "v2", "--steps", DIAG_STEPS], False),
        (f"e2_probe_final_s{s}", probe(s, "", "gen.pt"), False),
        (f"e2_probe7059_s{s}", probe(s, "_at7059", "gen_step07059.pt", ["--skip_sampled"]), False),
        (f"e2_probe3750_s{s}", probe(s, "_at3750", "gen_step03750.pt", ["--skip_sampled"]), False)]) for s in SEEDS}
    e1_eval = {s: Chain(f"e1_eval_s{s}", [
        (f"e1_eval_s{s}", [os.path.join(HERE, "hrc_flat_eval.py"), "--arm", f"{E1}_s{s}", "--what", "final,at3750,curve"], True),
        (f"e1_score_s{s}", E("score", "--arm", f"{E1}_s{s}"), False),
        (f"e1_score3750_s{s}", E("score", "--arm", f"{E1}_s{s}_at3750"), False)]) for s in SEEDS}
    e1_said = False
    while True:
        for s in SEEDS:
            e1[s].poll(); e2[s].poll()
            if e1[s].done:
                e1_eval[s].poll()
            elif e1[s].failed and e1_eval[s].failed is None:
                e1_eval[s].failed = ("training", "failed")
        if all(e1[s].done for s in SEEDS) and not e1_said:
            e1_said = True; say("E1 trained (7,500 steps) at both seeds")
        chains = list(e2.values()) + list(e1_eval.values())
        if all(c.done or c.failed for c in chains) and all(t.done or t.failed for t in e1.values()):
            break
        time.sleep(30)
    ok = all(c.done for c in chains)
    say("all §12 jobs finished" if ok else "§12 jobs ended with failures",
        failed={c.name: c.failed for c in chains if c.failed})
    p = launch("analyze", [os.path.join(HERE, "hrc_analyze_exp12.py")], gpu=False)
    rc = p.wait()
    say("analysis written" if rc == 0 else "analysis failed", rc=rc)


if __name__ == "__main__":
    main()
