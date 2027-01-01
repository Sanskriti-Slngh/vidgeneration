"""Approach D runner (APPROACH_D_PREREGISTRATION.md §7-§8; approved 2027-01-01, option A, cap 1.90 union GPU-hours; 2.20 after run 1).
Refuses without the Phase B marker and runs/hrc/SD_D_APPROVED. A GPU phase launches only if

    current ledger + the phase estimate <= hrc_sd_d.D_LIMIT_H (= 9.3672 h at approval + 2.20 h = 11.5672 h)

Phases (jobs of a phase run concurrently; the next phase starts after all of them end):
  train_a_s40  MEAS_s40 || RANDB_s40     train_b_s40  DENSE_s40 || EMPTY_s40
  train_a_s41  MEAS_s41 || RANDB_s41     train_b_s41  DENSE_s41 || EMPTY_s41
  eval_D1_rmce gpu eval --items rmce s40 || s41 (MEAS, RANDB, DENSE, EMPTY): RM-CE, decides H-A
  cpu_D1_rmce  analyze -> results/hrc/sd_d/d1_rmce.json (A answered here)
  gate_gen     generation needs runs/hrc/SD_D_GEN_APPROVED (user, 2027-01-01: pause after RM-CE; first a small real-GPU
               generation + scoring smoke; full generation only after separate approval). Without the marker the runner
               stops here with status "rmce_complete_gen_awaiting_approval"
  eval_D1_gen  gpu eval --items gen s40 || s41: generation (3 keys + 2nd realization), xdec, COV, sdgen, DENSE struct
  cpu_D1       score s40, s41; analyze -> results/hrc/sd_d/d1.json
  gate         D3 only if decide()["A"] == "PASS" (both seeds); otherwise D3_SKIPPED.json and stop (§7.6).
               D3 also needs runs/hrc/SD_D3_APPROVED: the preregistered ADAPT controller failed its CPU test
               (sd_d_adapt_constraint_cpu, 2027-01-01) and any fix needs the user's review; without the marker the
               runner stops here with status "d1_complete_d3_awaiting_approval"
  train_D3     ADAPT_s40 || ADAPT_s41
  eval_D3      gpu eval --arms ADAPT s40 || s41
  cpu_D3       score; analyze -> results/hrc/sd_d/d.json
A trainer's safety stop (exit 4 decoder damage, exit 5 ADAPT constraint; FAILED.json written) marks that arm FAILED and
is not a runner failure: the siblings and later phases continue, and the arm's contrasts become None. Any other non-zero
exit stops the runner after the phase (the sibling finishes). A phase whose outputs exist is skipped (resume).
Nothing here launches S4 or any other experiment. Status: runs/hrc/sd_d/runner_status.json.
Final state 2027-01-01: d1_complete_d3_awaiting_approval (D1 complete, reading R2; D3 not run; APPROACH_D_POSTMORTEM.md).
usage: venv python rncm/hrc/hrc_sd_d_run.py"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
import hrc_sd_d as DD  # noqa: E402

PY = sys.executable
SAFETY_CODES = (4, 5)
EST = dict(train=DD.EST_H["train_window"], eval_D1_rmce=0.16, eval_D1_gen=0.40, train_D3=DD.EST_H["adapt_window"], eval_D3=DD.EST_H["adapt_eval"])


class Phase:
    def __init__(self, name, gpu, est, jobs, done, pre=None, gate=None):
        self.name, self.gpu, self.est, self.jobs, self.done, self.pre, self.gate = name, gpu, est, jobs, done, pre, gate


D3_MARK = os.path.join(H.RUNS, "SD_D3_APPROVED")
GEN_MARK = os.path.join(H.RUNS, "SD_D_GEN_APPROVED")


def build_phases(models, root, res, py=PY, hrc=HERE, d3_mark=None, gen_mark=None):
    d3_mark = d3_mark or D3_MARK
    gen_mark = gen_mark or GEN_MARK
    tr, ev = os.path.join(hrc, "hrc_sd_d_train.py"), os.path.join(hrc, "hrc_sd_d_eval.py")
    gdir = lambda arm, s: os.path.join(models, f"gen_{DD.arm_name(arm, s)}")
    trained = lambda arm, s: os.path.exists(os.path.join(gdir(arm, s), "gen.pt")) or os.path.exists(os.path.join(gdir(arm, s), "FAILED.json"))

    def train(arm, s, est):
        return (DD.arm_name(arm, s), [py, tr, "--arm", arm, "--seed", str(s), "--device", "cuda", "--out", gdir(arm, s),
                                      "--est_h", str(est)])

    def evj(s, arms, est, items="rmce,gen"):
        return (f"eval_s{s}_{'-'.join(arms)}_{items.replace(',', '+')}",
                [py, ev, "gpu", "--seed", str(s), "--arms", ",".join(arms), "--items", items, "--device", "cuda",
                 "--root", root, "--models", models, "--est_h", str(est)])

    def cpu(out_name):
        return [(f"score_s{s}", [py, ev, "score", "--seed", str(s), "--root", root]) for s in DD.SEEDS] + \
               [(f"analyze_{out_name}", [py, ev, "analyze", "--root", root, "--models", models, "--res", res, "--out_name", out_name])]

    def seed_done(s, arms, items="rmce,gen"):
        import hrc_sd_d_eval as E
        return os.path.exists(E.done_marker(root, s, list(arms), items))

    def eval_done(arms, items="rmce,gen"):
        return lambda: all(seed_done(s, arms, items) for s in DD.SEEDS)

    def gate():
        p = os.path.join(res, "d1.json")
        dec = json.load(open(p))["decision"] if os.path.exists(p) else {}
        ok = dec.get("A") == "PASS"
        if not ok:
            json.dump(dict(A=dec.get("A"), reason="D3 runs only if A-PASS at both seeds (PREREGISTRATION §7.6)",
                           at=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(root, "D3_SKIPPED.json"), "w", newline="\n"), indent=1)
        if ok and not os.path.exists(d3_mark):
            return "awaiting"
        return ok

    half = EST["train"] / 2
    phases = []
    for s in DD.SEEDS:
        for tag, arms in (("a", ("MEAS", "RANDB")), ("b", ("DENSE", "EMPTY"))):
            phases.append(Phase(f"train_{tag}_s{s}", True, EST["train"], lambda arms=arms, s=s: [train(x, s, half) for x in arms if not trained(x, s)],
                                lambda arms=arms, s=s: all(trained(x, s) for x in arms)))
    phases += [
        # H-A first: RM-CE of every arm, then its analysis (d1_rmce.json), so the structural question is answered even if
        # the budget stops before generation
        Phase("eval_D1_rmce", True, EST["eval_D1_rmce"], lambda: [evj(s, DD.D1_ARMS, EST["eval_D1_rmce"] / 2, "rmce") for s in DD.SEEDS
                                                                    if not seed_done(s, DD.D1_ARMS, "rmce")], eval_done(DD.D1_ARMS, "rmce")),
        Phase("cpu_D1_rmce", False, 0.0, lambda: [(f"analyze_d1_rmce.json", [py, ev, "analyze", "--root", root, "--models", models,
                                                   "--res", res, "--out_name", "d1_rmce.json"])],
              lambda: os.path.exists(os.path.join(res, "d1_rmce.json"))),
        Phase("gate_gen", False, 0.0, lambda: [], lambda: True, gate=lambda: True if os.path.exists(gen_mark) else "awaiting_gen"),
        Phase("eval_D1_gen", True, EST["eval_D1_gen"], lambda: [evj(s, DD.D1_ARMS, EST["eval_D1_gen"] / 2, "gen") for s in DD.SEEDS
                                                                  if not seed_done(s, DD.D1_ARMS, "gen")], eval_done(DD.D1_ARMS, "gen")),
        Phase("cpu_D1", False, 0.0, lambda: cpu("d1.json"), lambda: os.path.exists(os.path.join(res, "d1.json"))),
        Phase("gate", False, 0.0, lambda: [], lambda: True, gate=gate),
        Phase("train_D3", True, EST["train_D3"], lambda: [train("ADAPT", s, EST["train_D3"] / 2) for s in DD.SEEDS if not trained("ADAPT", s)],
              lambda: all(trained("ADAPT", s) for s in DD.SEEDS)),
        Phase("eval_D3", True, EST["eval_D3"], lambda: [evj(s, ("ADAPT",), EST["eval_D3"] / 2) for s in DD.SEEDS if not seed_done(s, ("ADAPT",))],
              eval_done(("ADAPT",))),
        Phase("cpu_D3", False, 0.0, lambda: cpu("d.json"), lambda: os.path.exists(os.path.join(res, "d.json"))),
    ]
    return phases


def launch_subprocess(jobs, logdir):
    os.makedirs(logdir, exist_ok=True)
    procs = []
    for name, argv in jobs:
        f = open(os.path.join(logdir, f"sd_d_{name}.log"), "a")
        procs.append((name, subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, cwd=os.path.dirname(HERE)), f))
    out = []
    for name, p, f in procs:
        out.append((name, p.wait()))
        f.close()
    return out


def run(phases, launch, total_fn, status_path, serial_cpu=True):
    hist = []

    def write(status, **kw):
        rec = dict(status=status, at=time.strftime("%Y-%m-%d %H:%M:%S"), d_limit_h=DD.D_LIMIT_H, history=hist, **kw)
        os.makedirs(os.path.dirname(status_path), exist_ok=True)
        json.dump(rec, open(status_path, "w", newline="\n"), indent=1)
        print(json.dumps({k: v for k, v in rec.items() if k != "history"}), flush=True)
        return rec
    for ph in phases:
        if ph.gate is not None:
            g = ph.gate()
            if g == "awaiting_gen":
                hist.append(dict(phase=ph.name, gate="RM-CE done; generation awaiting approval"))
                return write("rmce_complete_gen_awaiting_approval", phase=ph.name,
                             message="RM-CE and d1_rmce.json done; generation needs runs/hrc/SD_D_GEN_APPROVED (user's pause)")
            if g == "awaiting":
                hist.append(dict(phase=ph.name, gate="A passed; D3 awaiting approval"))
                return write("d1_complete_d3_awaiting_approval", phase=ph.name,
                             message="A-PASS at both seeds; D3 needs runs/hrc/SD_D3_APPROVED (controller fix under review)")
            if not g:
                hist.append(dict(phase=ph.name, gate="closed"))
                return write("complete_no_d3", phase=ph.name, message="A did not pass at both seeds: D3 (ADAPT) not run (§7.6)")
            hist.append(dict(phase=ph.name, gate="open"))
            continue
        if ph.done():
            hist.append(dict(phase=ph.name, skipped="outputs exist"))
            continue
        jobs = ph.jobs()
        if ph.gpu:
            ok, msg = DD.d_budget_check(total_fn(), ph.est)
            if not ok:
                return write("budget_stop", phase=ph.name, message=msg + "; nothing launched (§7.1)")
            hist.append(dict(phase=ph.name, budget=msg))
        t0 = time.time()
        if ph.gpu or not serial_cpu:
            res = launch(jobs)
        else:
            res = []
            for j in jobs:                       # CPU: scoring first, analysis last (it reads the scores)
                res += launch([j])
        safety = [(n, c) for n, c in res if c in SAFETY_CODES and ph.name.startswith("train")]
        hist.append(dict(phase=ph.name, jobs=[n for n, _ in jobs], returncodes=dict(res), seconds=round(time.time() - t0),
                         safety_stops=safety or None))
        bad = [(n, c) for n, c in res if c != 0 and (n, c) not in safety]
        if bad:
            return write("failed", phase=ph.name, failed_jobs=bad, message="a job failed; no later phase launched")
        if not ph.done():
            return write("failed", phase=ph.name, message="phase ended without its outputs; no later phase launched")
    return write("complete")


def main(argv=None, launch=None, total_fn=None, models=None, root=None, res=None, mark=None, d3_mark=None, gen_mark=None):
    H.require_gpu_approval("Approach D runner")
    mark = mark or DD.MARK
    if not os.path.exists(mark):
        raise SystemExit(f"refused: {mark} missing (Approach D not approved)")
    root = root or DD.ROOT
    models = models or root
    res = res or DD.RES
    total_fn = total_fn or H.C.ledger.total
    launch = launch or (lambda jobs: launch_subprocess(jobs, os.path.join(H.RES, "logs")))
    return run(build_phases(models, root, res, d3_mark=d3_mark, gen_mark=gen_mark), launch, total_fn, os.path.join(root, "runner_status.json"))


if __name__ == "__main__":
    r = main()
    sys.exit(0 if r["status"] in ("complete", "complete_no_d3", "d1_complete_d3_awaiting_approval", "rmce_complete_gen_awaiting_approval") else 2)
