"""Run a resumable job until it exits 0, restarting it after native crashes (this VM's intermittent access
violations, REVIEW_RESPONSE.md). Any other non-zero exit (a Python exception: a real bug or a technical-gate failure)
stops supervision immediately. Every attempt is logged to results/cpu_crash_log.jsonl.
usage: python rncm/tools/supervise.py MAX_RESTARTS LOGFILE script.py [args...]"""
import json, os, subprocess, sys, time

CRASH = {3221225477, -1073741819, 139, -11, 3221226505}   # access violation / segfault / heap corruption
n, logfile, cmd = int(sys.argv[1]), sys.argv[2], [sys.executable, "-u"] + sys.argv[3:]
log = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "cpu_crash_log.jsonl")
for k in range(1, n + 2):
    t = time.time()
    with open(logfile, "a") as out:
        r = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
    with open(log, "a") as f:
        f.write(json.dumps(dict(cmd=sys.argv[3:], attempt=k, code=r.returncode, s=round(time.time() - t, 1),
                                time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    if r.returncode == 0:
        sys.exit(0)
    if r.returncode not in CRASH:
        print(f"stopped: exit {r.returncode} (not a native crash)")
        sys.exit(r.returncode)
    print(f"attempt {k}: native crash {r.returncode}, restarting", flush=True)
sys.exit(1)
