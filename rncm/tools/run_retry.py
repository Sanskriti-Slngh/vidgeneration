"""Run a deterministic CPU script until it exits 0 (at most N attempts), logging native crashes.

torch 2.9.1's CPU convolution crashes intermittently (access violation) on this VM, reproduced with random inputs and the
unchanged ncm_mac locator under every setting tried (oneDNN on/off, 1 or 16 threads). The scripts wrapped here are fully
seeded, so a retry gives the same result. usage: python rncm/tools/run_retry.py N script.py [args...]"""
import json, os, subprocess, sys, time

n, cmd = int(sys.argv[1]), [sys.executable, "-u"] + sys.argv[2:]
log = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "cpu_crash_log.jsonl")
for k in range(1, n + 1):
    t = time.time()
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    with open(log, "a") as f:
        f.write(json.dumps(dict(cmd=sys.argv[2:], attempt=k, code=r.returncode, s=round(time.time() - t, 1),
                                time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    if r.returncode == 0:
        print(f"ok after {k} attempt(s)")
        sys.exit(0)
    print(f"attempt {k}: exit {r.returncode}", r.stderr.strip().splitlines()[-1:] if r.stderr else "")
sys.exit(1)
