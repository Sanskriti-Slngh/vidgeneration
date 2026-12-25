"""Study-1 stage scheduler: runs the approved S1a / S1b jobs in dependency order, at most MAX_GPU GPU jobs and MAX_CPU
CPU jobs at a time, each under tools/supervise.py (GPU jobs with SUPERVISE_GPU=1, so every attempt enters the ledger).
Applies the preregistered stops (prereg/S1.md section 2):
  - technical gate D-TECH: share of C's held-out single-intervention pairs degenerate > 0.5 (tokdiag_C.json) -> stop
  - any job failing with a Python error (non-finite loss, OOM, budget exceeded, bug) -> stop launching, report
On a stop, the scheduler terminates the jobs it started and exits non-zero. Jobs already finished (their output file
exists) are skipped, so the scheduler can be restarted. State: results/s1/sched_state.json; log: runs/s1/sched.log.
usage: venv python rncm/tools/s1_sched.py
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import ledger  # noqa: E402

PY = sys.executable
# User decision 2026-12-24 (prereg/S1.md section 9): D-TECH stays recorded as FAIL; study 1 continues as exploratory.
CONTINUE_AFTER_DTECH = "--continue_after_dtech" in sys.argv
R, RES = os.path.join(HERE, "runs", "s1"), os.path.join(HERE, "results", "s1")
MAX_GPU, MAX_CPU = 3, 2
f = lambda *p: os.path.join(*p)

JOBS = []   # (name, kind, cmd args, done-file, dependency done-files)


def add(name, kind, args, done, deps=()):
    JOBS.append(dict(name=name, kind=kind, args=args, done=done, deps=list(deps)))


tok = {a: f(R, f"tok_{a}", "tok.pt") for a in "ABCD"}
gen = {a: f(R, f"gen_{a}", "gen.pt") for a in "ABCD"}
add("tok_D", "gpu", ["train_tok.py", "--arm", "D"], tok["D"])
add("tokdiag_C", "gpu", ["s1_tokdiag.py", "--arm", "C"], f(RES, "tokdiag_C.json"), [tok["C"]])
for a in "ABCD":
    add(f"gen_{a}", "gpu", ["train_gen.py", "--arm", a], gen[a], [tok[a], f(RES, "tokdiag_C.json")])
for a in "ABD":
    add(f"tokdiag_{a}", "gpu", ["s1_tokdiag.py", "--arm", a], f(RES, f"tokdiag_{a}.json"), [tok[a]])
for a in "ABCD":
    for ck in ("gen", "gen_120k", "gen_240k"):
        mark = f(R, "eval", f"{a}_{ck}", "edits.pt" if ck == "gen" else "fwd2.pt")
        add(f"evalgen_{a}_{ck}", "gpu", ["s1_eval.py", "gen", "--arm", a, "--ckpt", ck], mark, [gen[a]])
        add(f"evalscore_{a}_{ck}", "cpu", ["s1_eval.py", "score", "--arm", a, "--ckpt", ck],
            f(R, "eval", f"{a}_{ck}", "edits.json" if ck == "gen" else "fwd2.npz"), [mark])


# probes last (2026-12-24, 22:20): probes A took 90 min on the shared GPU; the generator evaluations are the primary
# readouts and the probes feed only the H-EF signature (not promotable after D-TECH), so they run after the evaluations
for a in "ABCD":
    add(f"probes_{a}", "gpu", ["probes.py", "--arm", a], f(RES, f"probes_{a}.json"), [tok[a]])


def running_elsewhere(job):
    """True if a process with this job's command line is already running (e.g. started by an earlier scheduler)."""
    r = subprocess.run(["wmic", "process", "where", "name='python.exe'", "get", "commandline"], capture_output=True, text=True)
    want = " ".join(job["args"])
    return any(want in " ".join(line.split()) and "supervise.py" not in line for line in r.stdout.splitlines())


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(f(R, "sched.log"), "a") as fh:
        fh.write(line + "\n")


def gate_dtech():
    p = f(RES, "tokdiag_C.json")
    if not os.path.exists(p):
        return None
    share = json.load(open(p))["pairs_single"]["swap_diag"]["share_degenerate"]
    return share


def main():
    os.makedirs(R, exist_ok=True)
    running, done, failed = {}, set(), None
    gate_logged = False
    while True:
        for name, (proc, job) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[name]
            if rc == 0 and os.path.exists(job["done"]):
                done.add(name); log(f"done {name}")
            else:
                failed = f"{name} exited {rc}"; log(f"FAILED {failed}")
        share = gate_dtech()
        if share is not None and not gate_logged:
            log(f"D-TECH gate: share of C's held-out pairs degenerate = {share:.4f} (stop if > 0.5)"
                + (" -> FAIL recorded; continuing by user decision 2026-12-24" if CONTINUE_AFTER_DTECH and share > 0.5 else ""))
            gate_logged = True
        if share is not None and share > 0.5 and not CONTINUE_AFTER_DTECH:
            failed = f"technical gate D-TECH: share degenerate {share:.4f} > 0.5"
        if failed:
            for name, (proc, _) in running.items():
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                log(f"terminated {name} (stop)")
            json.dump(dict(stopped=failed, done=sorted(done)), open(f(RES, "sched_state.json"), "w"), indent=1)
            log(f"STOP: {failed}"); sys.exit(2)
        pending = [j for j in JOBS if j["name"] not in done and j["name"] not in running and not os.path.exists(j["done"])]
        for j in JOBS:
            if j["name"] not in done and os.path.exists(j["done"]) and j["name"] not in running:
                done.add(j["name"])
        n_gpu = sum(1 for _, (p, jj) in running.items() if jj["kind"] == "gpu")
        ext = [j for j in pending if running_elsewhere(j)]
        n_gpu += sum(1 for j in ext if j["kind"] == "gpu")
        n_cpu_ext = sum(1 for j in ext if j["kind"] == "cpu")
        pending = [j for j in pending if j not in ext]
        n_cpu = sum(1 for _, (p, jj) in running.items() if jj["kind"] == "cpu") + n_cpu_ext
        for j in pending:
            if not all(os.path.exists(d) for d in j["deps"]):
                continue
            if j["kind"] == "gpu" and n_gpu >= MAX_GPU or j["kind"] == "cpu" and n_cpu >= MAX_CPU:
                continue
            if j["kind"] == "gpu" and ledger.total() >= ledger.CAP_H - 0.05:
                failed = f"ledger at cap before {j['name']}"; break
            env = dict(os.environ, SUPERVISE_GPU="1" if j["kind"] == "gpu" else "0")
            logf = f(R, j["name"] + ".log")
            proc = subprocess.Popen([PY, f(HERE, "tools", "supervise.py"), "5", logf] + j["args"], cwd=HERE, env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running[j["name"]] = (proc, j)
            log(f"start {j['name']} (ledger {ledger.total():.2f} h)")
            if j["kind"] == "gpu":
                n_gpu += 1
            else:
                n_cpu += 1
        json.dump(dict(running=sorted(running), done=sorted(done), ledger_h=round(ledger.total(), 3)),
                  open(f(RES, "sched_state.json"), "w"), indent=1)
        if not running and not ext and all(j["name"] in done or os.path.exists(j["done"]) for j in JOBS):
            log("all scheduled S1 jobs done"); return
        time.sleep(30)


if __name__ == "__main__":
    main()
