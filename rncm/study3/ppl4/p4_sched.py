"""PPL-4 scheduler (PROTOCOL_PPL4.md §5-§6): a mechanical copy of study3/ppl3/p3_sched.py (every guard, launch rule,
pause / resume, pre-cap and hard-stop rule unchanged) with: the PPL-4 ledger (results/s3/ppl4/gpu_ledger.json, cap 8.0
union GPU-hours, everything included), the job list p4_jobs.py, logs / state / failed markers under runs/s3/ppl4 and
results/s3/ppl4, the CPU-extended controller pausectl4.Controller (throughput pause rule unchanged; CPU attribution;
resume also needs low machine CPU), and MAX_GPU set from the pre-launch profile (results/s3/ppl4/profile.json).
2026-12-29 (operational, after four trainings hung 02:47-06:24 unnoticed): a running training with no throughput row
for 15 min is killed (our tree only), its [launch, kill] interval is entered in the ledger (as for wall-limit kills,
whose supervisor entry is lost with the tree), and it is relaunched from its checkpoint (failed after 3 hangs).
It terminates only process trees it started; other users' processes are never touched.
usage: venv python rncm/study3/ppl4/p4_sched.py
"""
import importlib, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p4common as P  # noqa: E402  (sets the PPL-4 ledger / crash-log / thread env, inherited by children)
import ledger  # noqa: E402
import pausectl4 as pausectl  # noqa: E402
import pausectl as PC3  # noqa: E402
C = P.C

PY = sys.executable
MAX_GPU = json.load(open(os.path.join(P.RES, "profile.json")))["max_gpu"]
_rev = os.path.join(P.RES, "concurrency_revision.json")     # 2026-12-29: memory criterion re-applied with the measured
if os.path.exists(_rev):                                      # validation-step peak (see the file)
    MAX_GPU = min(MAX_GPU, json.load(open(_rev))["max_gpu"])
MAX_CPU = 2
CAP_H, STOP_LAUNCH_H, MARGIN_H = 10.5, 10.2, 0.15  # 2026-12-29: cap raised 8.0 -> 10.5 by the user's written approval (evaluations only; PROTOCOL_PPL4.md §6.4).
assert ledger.CAP_H == CAP_H and ledger.PATH == P.LEDGER_P4
FAILED = os.path.join(P.RUNS, "failed")
os.makedirs(FAILED, exist_ok=True)
LOG = os.path.join(P.RUNS, "sched.log")
PAUSE_DIR = os.path.join(P.RUNS, "pause")
os.makedirs(PAUSE_DIR, exist_ok=True)
PRECAP_H, MIN_USEFUL_H = 0.04, 0.25
assert ledger.RETRY_VERSION >= 2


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


def projected(running, extra_h):
    """union of the ledger, running GPU jobs extended to their wall limit (1.1 x wall_h), and [now, now + extra_h]."""
    now = time.time()
    # 2026-12-28: a running job that the pre-cap step can checkpoint (resumable) or stop keeping its completed parts
    # (resumable_kill) is projected MIN_USEFUL_H ahead, not to its full wall limit (it never runs into the hard stop).
    ext = lambda j, t: (min(t + 1.1 * j["wall_h"] * 3600, now + MIN_USEFUL_H * 3600) if (j.get("resumable") or j.get("resumable_kill"))
                        else t + 1.1 * j["wall_h"] * 3600)
    jobs = list(ledger._load()["jobs"]) + [dict(t0=t, t1=max(now, ext(j, t))) for (_, j, t) in running.values() if j["kind"] == "gpu"]
    if extra_h:
        jobs.append(dict(t0=now, t1=now + extra_h * 3600))
    return ledger._union_h(jobs)


def kill(proc):
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)


def pause_file(name):
    return os.path.join(PAUSE_DIR, name)


def tput_path(job):
    return os.path.join(P.RUNS, f"gen_{job['args'][job['args'].index('--name') + 1]}", "tput.jsonl")


HANG_S = 900               # 2026-12-29 (after the 02:47-06:24 hang): a running training with no tput row for 15 min
MAX_HANG_KILLS = 3         # (and launched > 15 min ago) is hung: kill our tree, record its interval, relaunch


def last_tput_t(job):
    p = tput_path(job)
    try:
        with open(p) as f:
            rows = f.read().strip().splitlines()
        return json.loads(rows[-1])["t"] if rows else 0.0
    except (OSError, ValueError, KeyError):
        return 0.0


def record_kill(name, job, t_launch, why):
    """a process tree we killed writes no ledger close and no supervisor entry: record [launch, now] (it held the GPU)
    and close the job's open entries at their last tick."""
    run = job["args"][job["args"].index("--name") + 1] if "--name" in job["args"] else name
    try:
        with ledger._Lock():
            d = ledger._load()
            for e in d["jobs"]:
                if not e.get("done", True) and e["label"].endswith(" " + run) and e["t0"] >= t_launch - 5:
                    e["done"] = True; e["note"] = f"killed by the scheduler ({why}); interval to the kill recorded separately"
            now = time.time()
            d["jobs"].append(dict(label=f"scheduler-recorded GPU hold: {name} ({why})", start=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_launch)),
                                  t0=t_launch, t1=now, hours=round((now - t_launch) / 3600, 4), done=True))
            ledger._save(d)
    except Exception as e:                                   # noqa: BLE001
        log(f"ledger record of the kill of {name} failed: {e}")


def main():
    hang_kills = {}
    running = {}            # name -> (proc, job, launch time)
    stopping = {}           # name -> (proc, job, launch time): pause requested / stopped by us (not failures)
    asked = {}              # name -> time the pause / stop was requested
    wall_kills = {}
    stopped_launch = budget_stop = False
    ctl = pausectl.Controller(os.path.join(P.RES, "pause_state.json"), log)
    for fn in os.listdir(PAUSE_DIR):                      # stale pause requests of an earlier scheduler
        os.remove(os.path.join(PAUSE_DIR, fn))
    log(f"scheduler start; ledger {ledger.total():.3f} h; pause controller mode {ctl.st['mode']}")

    def release_gpu(reason):
        """ask our trainings to checkpoint and exit; stop our evaluations (their completed parts stay on disk)."""
        for name, (proc, job, t) in list(running.items()):
            if job["kind"] != "gpu":
                continue
            if job.get("resumable"):
                open(pause_file(name), "w").write(reason)
                log(f"pause requested: {name} ({reason})")
            else:
                kill(proc)
                log(f"stopped {name} ({reason}; completed parts kept, relaunched later)")
            stopping[name] = (proc, job, t); asked[name] = time.time()
            del running[name]

    while True:
        import p4_jobs
        importlib.reload(p4_jobs)
        JOBS = p4_jobs.jobs()
        for name, (proc, job, t) in list(stopping.items()):
            rc = proc.poll()
            if rc is None:
                if time.time() - asked[name] > 900:        # no checkpoint within 15 min: stop it (last checkpoint kept)
                    kill(proc); log(f"pause timeout: terminated {name}")
                else:
                    continue
            del stopping[name]; ctl.changed()
            if os.path.exists(pause_file(name)):
                os.remove(pause_file(name))
            if os.path.exists(job["done"]):
                log(f"done {name} (finished before the pause took effect)")
            else:
                log(f"released {name}: exit {rc}" + (" (paused at a full checkpoint)" if rc == 5 else ""))
        for name, (proc, job, t) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                if job.get("resumable") and time.time() - t > HANG_S and time.time() - max(t, last_tput_t(job)) > HANG_S:
                    kill(proc); del running[name]; ctl.changed(); record_kill(name, job, t, "hung: no progress for 15 min")
                    hang_kills[name] = hang_kills.get(name, 0) + 1
                    if hang_kills[name] > MAX_HANG_KILLS:
                        open(os.path.join(FAILED, name), "w").write("hung repeatedly")
                        log(f"HUNG {name} a {hang_kills[name]}th time: marked failed (checkpoint kept)")
                    else:
                        log(f"HUNG {name}: no progress for {HANG_S / 60:.0f} min; terminated our tree, interval recorded; relaunch from checkpoint")
                    continue
                if time.time() - t > 1.1 * job["wall_h"] * 3600:
                    kill(proc); del running[name]; ctl.changed(); record_kill(name, job, t, "wall limit")
                    wall_kills[name] = wall_kills.get(name, 0) + 1
                    if job.get("resumable_kill") and wall_kills[name] <= 2:
                        log(f"WALL LIMIT {name} after {(time.time() - t) / 3600:.2f} h: completed parts kept, will resume")
                    else:
                        open(os.path.join(FAILED, name), "w").write("wall limit")
                        log(f"WALL LIMIT {name}: terminated after {(time.time() - t) / 3600:.2f} h")
                continue
            del running[name]
            if job["kind"] == "gpu":
                ctl.changed()
            if rc == 0 and os.path.exists(job["done"]):
                log(f"done {name} ({(time.time() - t) / 3600:.2f} h wall)")
            elif rc == 4 and job.get("resumable"):
                log(f"wall-limit exit {name} after {(time.time() - t) / 3600:.2f} h: checkpoint kept, will resume")
            elif rc == 5 and job.get("resumable"):
                log(f"paused {name} (exit 5, full checkpoint)")
            else:
                open(os.path.join(FAILED, name), "w").write(f"exit {rc}")
                log(f"FAILED {name}: exit {rc} (see runs/s3/ppl4/{name}.log)")
        live = live_total(dict(running, **stopping))
        if live >= CAP_H:
            for name, (proc, _, _) in list(running.items()) + list(stopping.items()):
                kill(proc); log(f"HARD STOP: terminated {name}")
            log(f"HARD STOP at live {live:.3f} h >= cap {CAP_H}")
            json.dump(dict(stopped="cap", live_h=live), open(os.path.join(P.RES, "sched_state.json"), "w"), indent=1)
            sys.exit(2)
        if live >= CAP_H - PRECAP_H and not budget_stop:
            budget_stop = stopped_launch = True
            log(f"BUDGET: live {live:.3f} h >= {CAP_H - PRECAP_H:.2f} h: checkpointing / stopping our GPU jobs before the cap")
            release_gpu("budget")
        if live >= STOP_LAUNCH_H and not stopped_launch:
            stopped_launch = True; log(f"launches stopped: live {live:.3f} h >= {STOP_LAUNCH_H}")
        n = dict(gpu=sum(j["kind"] == "gpu" for _, j, _ in running.values()), cpu=sum(j["kind"] == "cpu" for _, j, _ in running.values()))
        # ---- pause controller
        ours_on_gpu = n["gpu"] > 0 or any(j["kind"] == "gpu" for _, j, _ in stopping.values())
        if running or stopping:
            if ctl.st["mode"] == "run":
                ctl.progress()
        if ctl.st["mode"] == "run" and not budget_stop:
            trains = [tput_path(j) for _, j, _ in running.values() if j.get("resumable")]
            if ctl.check_degraded(trains, n["gpu"]):
                ctl.pause("sustained throughput degradation"); release_gpu("contention")
                n["gpu"] = 0
        elif ctl.st["mode"] == "paused":
            ctl.sample_util(ours_on_gpu)
            if not ours_on_gpu:
                ctl.may_resume()
        paused = ctl.st["mode"] == "paused"
        if ctl.stalled():
            log(f"STALL: no progress for {PC3.STALL_S / 3600:.0f} h (mode {ctl.st['mode']}); checkpoints kept; scheduler stops")
            release_gpu("stall")
            json.dump(dict(stopped="stall", live_h=live, pause=ctl.st), open(os.path.join(P.RES, "sched_state.json"), "w"), indent=1)
            while stopping:
                time.sleep(10)
                for name, (proc, _, _) in list(stopping.items()):
                    if proc.poll() is not None:
                        del stopping[name]
            sys.exit(3)
        pending = []
        for j in JOBS:
            if j["name"] in running or j["name"] in stopping or os.path.exists(j["done"]) or os.path.exists(os.path.join(FAILED, j["name"])):
                continue
            pending.append(j)
            if not os.path.exists(os.path.join(C.RNCM, j["args"][0])) or not all(os.path.exists(d) for d in j["deps"]):
                continue
            if j["kind"] == "gpu" and (stopped_launch or paused or n["gpu"] >= MAX_GPU):
                continue
            if j["kind"] == "cpu" and n["cpu"] >= MAX_CPU:
                continue
            if j["kind"] == "gpu" and j.get("low_priority") and any(p["kind"] == "gpu" and not p.get("low_priority") for p in pending[:-1]):
                continue
            need = min(j["wall_h"], MIN_USEFUL_H) if (j.get("resumable") or j.get("resumable_kill")) else j["wall_h"]
            if j["kind"] == "gpu" and projected(running, need) > CAP_H - MARGIN_H:
                continue
            if j["kind"] == "gpu" and free_gb() < j.get("mem_gb", 8.4) + 2.0:
                log(f"waiting for GPU memory before {j['name']} (free {free_gb():.1f} GB)"); continue
            env = dict(os.environ, SUPERVISE_GPU="1" if j["kind"] == "gpu" else "0")
            if j["kind"] == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = "-1"
            if j.get("resumable"):
                env["RNCM_PAUSE_FILE"] = pause_file(j["name"])
                if os.path.exists(pause_file(j["name"])):
                    os.remove(pause_file(j["name"]))
            proc = subprocess.Popen([PY, os.path.join(C.RNCM, "tools", "supervise.py"), str(j.get("restarts", 5)),
                                     os.path.join(P.RUNS, j["name"] + ".log")] + j["args"], cwd=C.RNCM, env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running[j["name"]] = (proc, j, time.time())
            n[j["kind"]] += 1
            if j["kind"] == "gpu":
                ctl.changed()
            log(f"start {j['name']} (live {live:.3f} h)")
        # fix 2026-12-27 02:10: a status-file write that fails (Windows sharing violation while another process, e.g.
        # git, holds sched_state.json) crashed the scheduler at 02:06 with 3 jobs running. The status file is
        # informational only: a failed write is logged and skipped; every guard above is unchanged.
        try:
            with open(os.path.join(P.RES, "sched_state.json"), "w") as fh:
                json.dump(dict(running=sorted(running), stopping=sorted(stopping), mode=ctl.st["mode"], live_h=round(live, 3),
                               ledger_h=round(ledger.total(), 3), pending=[j["name"] for j in pending]), fh, indent=1)
        except OSError as e:
            log(f"status file not written ({e.__class__.__name__}); continuing")
        if not running and not stopping and not [j for j in pending if all(os.path.exists(d) for d in j["deps"]) and os.path.exists(os.path.join(C.RNCM, j["args"][0]))]:
            if not pending or stopped_launch:
                log("no runnable jobs left; scheduler exits"); return
        if not running and not stopping and not paused and stopped_launch and not [j for j in pending if j["kind"] == "cpu" and all(os.path.exists(d) for d in j["deps"])]:
            log("budget reached: no runnable CPU jobs, GPU launches stopped; scheduler exits"); return
        time.sleep(30)


if __name__ == "__main__":
    main()
