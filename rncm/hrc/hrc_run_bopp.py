"""Runner for PROTOCOL_HRC.md §13 (B-opp + REGEN matched control). GPU generation runs sequentially (s40, then s41;
the GPU is shared); each seed's CPU scoring starts as soon as its generation is saved; then the analysis.
Every stage is resumable (hrc_bopp.py skips finished outputs). Logs: results/hrc/logs/bopp_*.log.
usage: venv python rncm/hrc/hrc_run_bopp.py"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(HERE)
LOGS = os.path.join(RNCM, "results", "hrc", "logs")
BOPP = os.path.join(HERE, "hrc_bopp.py")


def run(name, args, env_extra=None, wait=True):
    env = dict(os.environ, **(env_extra or {}))
    f = open(os.path.join(LOGS, f"bopp_{name}.log"), "a")
    p = subprocess.Popen([sys.executable, "-u", BOPP] + args, cwd=RNCM, stdout=f, stderr=subprocess.STDOUT, env=env)
    if wait:
        rc = p.wait()
        print(name, "rc", rc, flush=True)
        if rc != 0:
            raise SystemExit(f"{name} failed (rc {rc}); see {f.name}")
    return p


def main():
    scorers = []
    for arm in ("HRCe2_s40", "HRCe2_s41"):
        run(f"gen_{arm}", ["gen", "--arm", arm])
        scorers.append((arm, run(f"score_{arm}", ["score", "--arm", arm], {"RNCM_THREADS": "4"}, wait=False)))
    for arm, p in scorers:
        rc = p.wait()
        print("score", arm, "rc", rc, flush=True)
        if rc != 0:
            raise SystemExit(f"score {arm} failed")
    run("analyze", ["analyze"], {"RNCM_THREADS": "4"})


if __name__ == "__main__":
    main()
