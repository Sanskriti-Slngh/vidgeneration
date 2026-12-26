"""Run a resumable job until it exits 0, restarting it after native crashes (this VM's intermittent access
violations, REVIEW_RESPONSE.md). Any other non-zero exit (a Python exception: a real bug or a technical-gate failure)
stops supervision immediately. Every attempt is logged to results/cpu_crash_log.jsonl.
With SUPERVISE_GPU=1 every attempt's full wall-clock interval is also entered in the GPU ledger (failed and crashed
attempts included; the ledger counts the union of intervals, so this never double-counts the job's own entry).
usage: python rncm/tools/supervise.py MAX_RESTARTS LOGFILE script.py [args...]"""
import json, os, subprocess, sys, time

if os.name == "nt":   # no "instruction referenced memory" dialog per crash: children inherit this error mode
    import ctypes
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)   # FAILCRITICALERRORS | NOGPFAULTERRORBOX | NOOPENFILEERRORBOX
CRASH = {3221225477, -1073741819, 139, -11, 3221226505}   # access violation / segfault / heap corruption
n, logfile, cmd = int(sys.argv[1]), sys.argv[2], [sys.executable, "-u"] + sys.argv[3:]
log = os.environ.get("RNCM_CRASH_LOG") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "cpu_crash_log.jsonl")  # Study 2 sets its own
for k in range(1, n + 2):
    t = time.time()
    with open(logfile, "a") as out:
        r = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
    with open(log, "a") as f:
        f.write(json.dumps(dict(cmd=sys.argv[3:], attempt=k, code=r.returncode, s=round(time.time() - t, 1),
                                time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    if os.environ.get("SUPERVISE_GPU") == "1":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ledger
        with ledger._Lock():
            d = ledger._load()
            d["jobs"].append(dict(label=f"supervisor attempt {k} (exit {r.returncode}): {' '.join(sys.argv[3:])}",
                                  start=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)), t0=t, t1=time.time(),
                                  hours=round((time.time() - t) / 3600, 4), done=True))
            ledger._save(d)
    if r.returncode == 0:
        sys.exit(0)
    if r.returncode not in CRASH:
        print(f"stopped: exit {r.returncode} (not a native crash)")
        sys.exit(r.returncode)
    print(f"attempt {k}: native crash {r.returncode}, restarting", flush=True)
sys.exit(1)
