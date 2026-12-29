"""GPU-hour ledger for the approved study-1 budget (hard cap, EXPERIMENT_ROADMAP.md 0.6).

Every process that holds the GPU opens a Job; its wall-clock interval from start to its last tick counts in full (idle
waiting included). results/gpu_ledger.json keeps one entry per job; total() is the length of the UNION of all job
intervals, i.e. hours during which the TITAN RTX held at least one of these jobs (two jobs sharing the GPU for an hour
count one hour; each job's own interval is also recorded). A job refuses to start, and
tick() raises, when the total would exceed CAP_H. Also caps this process at 20 GiB of GPU memory.
"""
import json, os, time

# Study 2 (2026-12-25) points RNCM_LEDGER / RNCM_LEDGER_CAP at its own ledger (results/s2/gpu_ledger.json, cap 12.0);
# the defaults are Study 1's, unchanged.
CAP_H = float(os.environ.get("RNCM_LEDGER_CAP", "16.0"))
PATH = os.environ.get("RNCM_LEDGER") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "gpu_ledger.json")


class BudgetExceeded(RuntimeError):
    pass


# RETRY_VERSION 2 (PPL-3, 2026-12-28): reads and the atomic replace retry on the Windows sharing violation
# (PermissionError) / torn read (JSONDecodeError) that crashed train_LAT40SG_s40 at 17:14 while a reader held the file.
RETRY_VERSION = 2


def _load():
    for i in range(80):
        if not os.path.exists(PATH):
            if os.path.exists(PATH + ".tmp") and i < 79:     # mid-replace: never mistake it for an empty ledger
                time.sleep(0.25); continue
            return dict(cap_h=CAP_H, jobs=[])
        try:
            with open(PATH) as f:
                return json.load(f)
        except (PermissionError, json.JSONDecodeError, FileNotFoundError):
            if i == 79:
                raise
            time.sleep(0.25)


def _union_h(jobs):
    iv = sorted((j["t0"], j["t1"]) for j in jobs)
    tot, cur = 0.0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    return (tot + (cur[1] - cur[0] if cur else 0.0)) / 3600


def _save(d):
    d["total_h"] = round(_union_h(d["jobs"]), 4)
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    for i in range(40):                          # Windows: replace fails while a reader holds the file open
        try:
            os.replace(PATH + ".tmp", PATH); return
        except PermissionError:
            if i == 39: raise
            time.sleep(0.25)


class _Lock:
    """Cross-process lock for the read-modify-write of the ledger (concurrent jobs)."""

    def __enter__(self):
        for _ in range(600):
            try:
                self.fd = os.open(PATH + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except (FileExistsError, PermissionError):   # Windows: PermissionError while another process deletes it
                try:
                    if time.time() - os.path.getmtime(PATH + ".lock") > 30:  # stale lock of a killed process
                        os.remove(PATH + ".lock")
                except OSError:
                    pass
                time.sleep(0.05)
        raise RuntimeError("ledger lock timeout")

    def __exit__(self, *a):
        os.close(self.fd)
        os.remove(PATH + ".lock")


def total():
    return _union_h(_load()["jobs"])


def live_total(now=None):
    """Union including every job still running, extended to now (the external watchdog's count: a job that hangs
    between ticks is still counted)."""
    now = now or time.time()
    jobs = [dict(j, t1=now if not j.get("done", True) else j["t1"]) for j in _load()["jobs"]]
    return _union_h(jobs)


class Job:
    def __init__(self, label, mem_gib=20.0):
        if total() >= CAP_H:
            raise BudgetExceeded(f"GPU ledger at {total():.2f} h >= cap {CAP_H} h")
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(min(1.0, mem_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
        self.label, self.t0, self.last = label, time.time(), 0.0
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        with _Lock():
            d = _load()
            self.idx = len(d["jobs"])
            d["jobs"].append(dict(label=label, start=time.strftime("%Y-%m-%d %H:%M:%S"), t0=self.t0, t1=self.t0, hours=0.0, done=False))
            _save(d)

    def tick(self, force=False, done=False):
        now = time.time()
        if not force and now - self.last < 60:
            return
        self.last = now
        with _Lock():
            d = _load()
            d["jobs"][self.idx]["hours"] = round((now - self.t0) / 3600, 4)
            d["jobs"][self.idx]["t1"] = now
            d["jobs"][self.idx]["done"] = done
            _save(d)
        if not done and d["total_h"] > CAP_H:
            raise BudgetExceeded(f"GPU ledger {d['total_h']:.2f} h exceeds cap {CAP_H} h during {self.label}")

    def close(self):
        self.tick(force=True, done=True)
