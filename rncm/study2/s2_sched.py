"""Study 2 scheduler with external hard stop (prereg/S2.md sections 2, 7).

Runs the jobs of s2_jobs.py (re-read every cycle, so jobs can be added while it runs) in list order (= priority order),
at most MAX_GPU GPU and MAX_CPU CPU jobs at once, each under tools/supervise.py (GPU jobs with SUPERVISE_GPU=1: every
attempt, crashed or failed, enters the Study 2 ledger). A job is done when its done-file exists. A job is skipped while its
script does not exist yet or a dependency is missing.

Safeguards:
  - live budget: union of the ledger's intervals plus [launch, now] of every job this scheduler is running. No launch when
    live >= STOP_LAUNCH_H; at live >= CAP_H every job this scheduler started is terminated (taskkill of its own process
    tree only) and the scheduler exits.
  - wall limit per job (s2_jobs wall_h; training scripts also exit cleanly at a checkpoint): terminate at 1.1 x wall_h.
  - free-memory check before a GPU launch: free >= the job's cap + 2 GB (nvidia-smi), otherwise wait.
  - a job that fails (non-crash error) is marked failed (runs/s2/failed/<name>) and not relaunched until that marker is
    removed; unrelated jobs continue. Other users' processes are never touched.
State: results/s2/sched_state.json; log runs/s2/sched.log.  usage: venv python rncm/study2/s2_sched.py
"""
import importlib, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402  (sets the Study 2 ledger / crash-log env, inherited by children)
import ledger  # noqa: E402

PY = sys.executable
MAX_GPU, MAX_CPU = 3, 2
CAP_H, STOP_LAUNCH_H = 12.0, 11.8
FAILED = os.path.join(C.RUNS2, "failed")
os.makedirs(FAILED, exist_ok=True)
LOG = os.path.join(C.RUNS2, "sched.log")


def log(msg):
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def free_gb():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip().splitlines()[0]) / 1024
    except Exception:
        return 0.0


def live_total(running):
    now = time.time()
    # fix 02:30 2026-12-26: count only GPU jobs. CPU jobs run with CUDA_VISIBLE_DEVICES=-1, open no ledger Job and use no
    # GPU-hours. Counting them made the live total grow during CPU-only scoring and would have hard-stopped scoring at 12.0.
    jobs = list(ledger._load()["jobs"]) + [dict(t0=t, t1=now) for (_, j, t) in running.values() if j["kind"] == "gpu"]
    return ledger._union_h(jobs)


def kill(proc):
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)


def main():
    running = {}            # name -> (proc, job, launch time)
    stopped_launch = False
    log(f"scheduler start; ledger {ledger.total():.3f} h")
    while True:
        import s2_jobs
        importlib.reload(s2_jobs)
        JOBS = s2_jobs.jobs()
        for name, (proc, job, t) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                if time.time() - t > 1.1 * job["wall_h"] * 3600:
                    kill(proc); del running[name]
                    open(os.path.join(FAILED, name), "w").write("wall limit")
                    log(f"WALL LIMIT {name}: terminated after {(time.time() - t) / 3600:.2f} h")
                continue
            del running[name]
            if rc == 0 and os.path.exists(job["done"]):
                log(f"done {name} ({(time.time() - t) / 3600:.2f} h wall)")
            else:
                open(os.path.join(FAILED, name), "w").write(f"exit {rc}")
                log(f"FAILED {name}: exit {rc} (see runs/s2/{name}.log)")
        live = live_total(running)
        if live >= CAP_H:
            for name, (proc, _, _) in running.items():
                kill(proc); log(f"HARD STOP: terminated {name}")
            log(f"HARD STOP at live {live:.3f} h >= cap {CAP_H}")
            json.dump(dict(stopped="cap", live_h=live), open(os.path.join(C.RES2, "sched_state.json"), "w"), indent=1)
            sys.exit(2)
        if live >= STOP_LAUNCH_H and not stopped_launch:
            stopped_launch = True; log(f"launches stopped: live {live:.3f} h >= {STOP_LAUNCH_H}")
        n = dict(gpu=sum(j["kind"] == "gpu" for _, j, _ in running.values()), cpu=sum(j["kind"] == "cpu" for _, j, _ in running.values()))
        pending = []
        for j in JOBS:
            if j["name"] in running or os.path.exists(j["done"]) or os.path.exists(os.path.join(FAILED, j["name"])):
                continue
            pending.append(j)
            if not os.path.exists(os.path.join(C.RNCM, j["args"][0])) or not all(os.path.exists(d) for d in j["deps"]):
                continue
            if j["kind"] == "gpu" and (stopped_launch or n["gpu"] >= MAX_GPU):
                continue
            if j["kind"] == "cpu" and n["cpu"] >= MAX_CPU:
                continue
            if j["kind"] == "gpu" and free_gb() < j.get("mem_gb", 8.4) + 2.0:
                log(f"waiting for GPU memory before {j['name']} (free {free_gb():.1f} GB)"); continue
            env = dict(os.environ, SUPERVISE_GPU="1" if j["kind"] == "gpu" else "0")
            if j["kind"] == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = "-1"
            proc = subprocess.Popen([PY, os.path.join(C.RNCM, "tools", "supervise.py"), str(j.get("restarts", 5)),
                                     os.path.join(C.RUNS2, j["name"] + ".log")] + j["args"], cwd=C.RNCM, env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running[j["name"]] = (proc, j, time.time())
            n[j["kind"]] += 1
            log(f"start {j['name']} (live {live:.3f} h)")
        json.dump(dict(running=sorted(running), live_h=round(live, 3), ledger_h=round(ledger.total(), 3),
                       pending=[j["name"] for j in pending]), open(os.path.join(C.RES2, "sched_state.json"), "w"), indent=1)
        if not running and not [j for j in pending if all(os.path.exists(d) for d in j["deps"]) and os.path.exists(os.path.join(C.RNCM, j["args"][0]))]:
            if not pending or stopped_launch:
                log("no runnable jobs left; scheduler exits"); return
        time.sleep(30)


if __name__ == "__main__":
    main()
