"""S1 runner for SD-HRC (PROTOCOL_HRC.md §14.2 run order, §14.6 compute protection). Written 2026-12-31; CPU-tested
only. It REFUSES to start without both approval markers (the Phase B GPU approval and runs/hrc/SD_S1_APPROVED, which is
not written), and it launches a GPU phase only if

    current ledger + that phase's estimate (union h; hrc_sd.S1_EST_H) <= hrc_sd.S1_LEDGER_LIMIT_H (10.05 h).

Phases (each phase's jobs run concurrently; the next phase starts only after every job of the current one has ended):
  train_s40   SDd_s40 || SDl_s40                      (GPU, train_pair)
  train_s41   SDd_s41 || SDl_s41                      (GPU, train_pair)
  lik_DL      hrc_sd_eval lik s40 || s41              (GPU, lik_DL)
  graphs      CPU: SDl's mean evaluation density d per seed; R3 fails -> SDr is not trained at that seed (§14.2);
              else random_graph(d, 63_000 + seed) -> runs/hrc/sd_s1/SDr_s<seed>_graph.pt
  train_R     SDr_s<seed> for the seeds kept           (GPU, train_pair)
  lik_R       hrc_sd_eval lik for those seeds          (GPU, lik_R)
  struct      hrc_sd_eval struct s40 || s41            (GPU, struct)
  gen         hrc_sd_eval gen s40 || s41               (GPU, gen; last, because no rule depends on it)
  cpu         sem and score for both seeds, then analyze (CPU; no budget)
A phase whose outputs already exist is skipped (the trainer resumes from ckpt.pt). If any job fails (non-zero exit,
e.g. the trainer's non-finite-loss stop) or a phase ends without its outputs, the runner lets the other jobs of that
phase finish, writes the status and STOPS: no later phase is launched. A budget refusal also stops cleanly, before
launching anything. Status: runs/hrc/sd_s1/runner_status.json.
usage: venv python rncm/hrc/hrc_sd_run_s1.py"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import hrc_sd as SD  # noqa: E402

PY = sys.executable
SEEDS = (40, 41)
GEN_CFGS = (("SDl", "sd"), ("SDl", "f22"), ("SDd", "f22"), ("SDr", "f22"), ("SDr", "sd"))   # = hrc_sd_eval.GEN_CFGS
DENSITY = (0.02, 0.90)                                                                         # = hrc_sd_eval.RULE
SEED_RM = 63_000


class Phase:
    def __init__(self, name, gpu, est, jobs, done, pre=None):
        self.name, self.gpu, self.est, self.jobs, self.done, self.pre = name, gpu, est, jobs, done, pre


def build_phases(models, root, py=PY, hrc=HERE):
    """models: directory with gen_<arm>/ (the trainer's default output); root: evaluation outputs."""
    gen_pt = lambda arm: os.path.join(models, f"gen_{arm}", "gen.pt")
    lik = lambda arm: os.path.join(root, arm, "lik.npz")
    graph = lambda s: os.path.join(root, f"SDr_s{s}_graph.pt")
    skip = lambda s: os.path.join(root, f"SDr_s{s}_SKIPPED_R3.json")
    kept = lambda: [s for s in SEEDS if not os.path.exists(skip(s))]
    tr = os.path.join(hrc, "hrc_sd_train.py")
    ev = os.path.join(hrc, "hrc_sd_eval.py")
    est = SD.S1_EST_H

    def train(kind, mode, s, extra=()):
        arm = f"{kind}_s{s}"
        return (arm, [py, tr, "--arm", arm, "--mode", mode, "--seed", str(s), "--init",
                      os.path.join(models, f"gen_HRCe2_s{s}", "gen.pt"), "--device", "cuda", "--est_h", str(est["train_pair"]),
                      *extra])

    def evj(stage, s, e):
        return (f"{stage}_s{s}", [py, ev, stage, "--seed", str(s), "--device", "cuda", "--root", root, "--models", models,
                                  "--est_h", str(e)])

    def graphs():
        os.makedirs(root, exist_ok=True)
        for s in SEEDS:
            if os.path.exists(graph(s)) or os.path.exists(skip(s)):
                continue
            L = np.load(lik(f"SDl_s{s}"))
            d = float(L["gates"][:, SD.OFFDIAG.numpy()].mean())
            if not (DENSITY[0] <= d <= DENSITY[1]):
                json.dump(dict(seed=s, density=d, reason="SDl fails R3; SDr not trained (PROTOCOL_HRC.md §14.2)"),
                          open(skip(s), "w", newline="\n"), indent=1)
            else:
                torch.save(SD.random_graph(d, SEED_RM + s), graph(s))
                json.dump(dict(seed=s, density=d, graph_seed=SEED_RM + s), open(graph(s) + ".json", "w", newline="\n"), indent=1)

    def gen_done():
        for s in SEEDS:
            for kind, method in GEN_CFGS:
                if os.path.exists(gen_pt(f"{kind}_s{s}")) and not os.path.exists(os.path.join(root, f"{kind}_s{s}", f"gen_{method}.pt")):
                    return False
        return True

    def cpu_jobs():
        j = [(f"{st}_s{s}", [py, ev, st, "--seed", str(s), "--root", root, "--models", models]) for st in ("sem", "score") for s in SEEDS]
        return j

    return [
        *[Phase(f"train_s{s}", True, est["train_pair"], lambda s=s: [train("SDd", "dense", s), train("SDl", "learned", s)],
                lambda s=s: os.path.exists(gen_pt(f"SDd_s{s}")) and os.path.exists(gen_pt(f"SDl_s{s}"))) for s in SEEDS],
        Phase("lik_DL", True, est["lik_DL"], lambda: [evj("lik", s, est["lik_DL"]) for s in SEEDS],
              lambda: all(os.path.exists(lik(f"{k}_s{s}")) for k in ("SDd", "SDl") for s in SEEDS)),
        Phase("graphs", False, 0.0, lambda: [], lambda: all(os.path.exists(graph(s)) or os.path.exists(skip(s)) for s in SEEDS), pre=graphs),
        Phase("train_R", True, est["train_pair"], lambda: [train("SDr", "fixed", s, ("--graph", graph(s))) for s in kept()],
              lambda: all(os.path.exists(gen_pt(f"SDr_s{s}")) for s in kept())),
        Phase("lik_R", True, est["lik_R"], lambda: [evj("lik", s, est["lik_R"]) for s in kept()],
              lambda: all(os.path.exists(lik(f"SDr_s{s}")) for s in kept())),
        Phase("struct", True, est["struct"], lambda: [evj("struct", s, est["struct"]) for s in SEEDS],
              lambda: all(os.path.exists(os.path.join(root, f"SDd_s{s}", "struct.npz")) for s in SEEDS)),
        Phase("gen", True, est["gen"], lambda: [evj("gen", s, est["gen"]) for s in SEEDS], gen_done),
        Phase("cpu", False, 0.0, cpu_jobs, lambda: os.path.exists(os.path.join(root, "CPU_DONE"))),
    ]


def launch_subprocess(jobs, logdir):
    """start every job, wait for all of them (a failing job does not stop its siblings). -> [(name, returncode)]"""
    os.makedirs(logdir, exist_ok=True)
    procs = []
    for name, argv in jobs:
        f = open(os.path.join(logdir, f"sd_s1_{name}.log"), "a")
        procs.append((name, subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, cwd=os.path.dirname(HERE)), f))
    out = []
    for name, p, f in procs:
        out.append((name, p.wait()))
        f.close()
    return out


def run(phases, launch, total_fn, status_path, finalize=None):
    """the runner loop. launch(jobs) -> [(name, returncode)]; total_fn() -> current ledger (union h)."""
    hist = []

    def write(status, **kw):
        rec = dict(status=status, at=time.strftime("%Y-%m-%d %H:%M:%S"), history=hist, **kw)
        os.makedirs(os.path.dirname(status_path), exist_ok=True)
        json.dump(rec, open(status_path, "w", newline="\n"), indent=1)
        print(json.dumps({k: v for k, v in rec.items() if k != "history"}), flush=True)
        return rec
    for ph in phases:
        if ph.done():
            hist.append(dict(phase=ph.name, skipped="outputs exist"))
            continue
        if ph.pre is not None:
            ph.pre()
        jobs = ph.jobs()
        if jobs:
            if ph.gpu:
                ok, msg = SD.s1_budget_check(total_fn(), ph.est)
                if not ok:
                    return write("budget_stop", phase=ph.name, message=msg + "; nothing launched (PROTOCOL_HRC.md §14.6)")
                hist.append(dict(phase=ph.name, budget=msg))
            t0 = time.time()
            res = launch(jobs)
            hist.append(dict(phase=ph.name, jobs=[n for n, _ in jobs], returncodes=dict(res), seconds=round(time.time() - t0)))
            bad = [(n, c) for n, c in res if c != 0]
            if bad:
                return write("failed", phase=ph.name, failed_jobs=bad, message="a job failed; no later phase launched")
        if ph.name == "cpu" and finalize is not None:
            finalize()
        if not ph.done():
            return write("failed", phase=ph.name, message="phase ended without its outputs; no later phase launched")
    return write("complete")


def main(argv=None, launch=None, total_fn=None, models=None, root=None, mark=None):
    mark = mark or os.path.join(H.RUNS, "SD_S1_APPROVED")
    H.require_gpu_approval("SD S1 runner")
    if not os.path.exists(mark):
        raise SystemExit(f"refused: {mark} missing (S1 is not approved)")
    models = models or H.RUNS
    root = root or os.path.join(H.RUNS, "sd_s1")
    phases = build_phases(models, root)
    total_fn = total_fn or H.C.ledger.total
    launch = launch or (lambda jobs: launch_subprocess(jobs, os.path.join(H.RES, "logs")))
    ev = os.path.join(HERE, "hrc_sd_eval.py")

    def finalize():
        r = launch([("analyze", [PY, ev, "analyze", "--root", root, "--models", models])])
        if all(c == 0 for _, c in r):
            open(os.path.join(root, "CPU_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    rec = run(phases, launch, total_fn, os.path.join(root, "runner_status.json"), finalize)
    return rec


if __name__ == "__main__":
    r = main()
    sys.exit(0 if r["status"] == "complete" else 2)
