"""PPL-3 pause / resume controller (approved by the user 2026-12-28 21:3x; cap unchanged at 8.0 union GPU-hours).

Used by p3_sched.py. Pure bookkeeping plus three measurements; it never touches a process it did not start.

PAUSE (sustained slowdown, measured by training throughput against comparable concurrency, not GPU utilisation):
  * each training worker appends (wall time, step) to gen_<name>/tput.jsonl every 25 steps;
  * a measurement window is WINDOW_S of rows that all lie after the last change in OUR GPU job set + GRACE_S (start-up,
    resume and concurrency changes excluded), i.e. our own concurrency n is constant through the window;
  * expected s/step at n of our concurrent GPU jobs: base(n) = BASE_1 + (n - 1) * SLOPE, from this tier's own
    measurements of the same workers (BASE_1 0.42: C0ST profile alone, 0.413 s/step, 12:3x; 4 concurrent: 0.91 s/step,
    steps 1-500 of the four trainings, 12:42-12:50);
  * degraded when the median over running trainings of measured / base(n) > DEGRADE_X (2.5; the slow phases today ran
    4.7-5.6 s/step at n = 4, i.e. 5-6 x; our own concurrent evaluations are counted in n);
  * two consecutive degraded windows (non-overlapping) = sustained: the scheduler then asks each training to save its
    full checkpoint and exit (pause file -> exit code 5) and stops its running evaluations (part-resumable: completed
    parts are kept, the part in progress is recomputed), so none of our processes holds the GPU.
RESUME (only while none of our processes holds the GPU, so the device's utilisation is other users' load):
  * not before the cooldown ends: COOLDOWN_S[k] after the k-th pause (20, 40, 80, 120, 120 ... min);
  * other users' load low: mean nvidia-smi utilisation over the last RESUME_WIN_S <= RESUME_UTIL_PCT, with >= 80% of
    that window sampled; free-memory gates of the launch rule apply as before.
STALL: no training progress (paused, or nothing runnable) for STALL_S (6 h) -> the scheduler stops and reports.
"""
import collections, json, os, subprocess, time

BASE_1, BASE_4 = 0.42, 0.91
SLOPE = (BASE_4 - BASE_1) / 3
DEGRADE_X = 2.5
WINDOW_S, GRACE_S = 600, 180
COOLDOWN_S = [1200, 2400, 4800, 7200]
RESUME_WIN_S, RESUME_UTIL_PCT = 600, 30.0
STALL_S = 6 * 3600


def base(n):
    return BASE_1 + max(0, n - 1) * SLOPE


def gpu_util():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def rate(tput_path, t_from, t_to):
    """s/step over rows with t in [t_from, t_to] (one process: rows of the latest pid only); None if < 0.8 of the window."""
    if not os.path.exists(tput_path):
        return None
    rows = []
    with open(tput_path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    if not rows:
        return None
    pid = rows[-1]["pid"]
    rows = [r for r in rows if r["pid"] == pid and t_from <= r["t"] <= t_to]
    if len(rows) < 2 or rows[-1]["t"] - rows[0]["t"] < 0.8 * (t_to - t_from) or rows[-1]["step"] <= rows[0]["step"]:
        return None
    return (rows[-1]["t"] - rows[0]["t"]) / (rows[-1]["step"] - rows[0]["step"])


class Controller:
    def __init__(self, state_path, log):
        self.path, self.log = state_path, log
        self.st = dict(mode="run", n_pauses=0, paused_at=None, cooldown_until=0.0, last_change=time.time(),
                       last_progress=time.time(), degraded_windows=[], history=[])
        if os.path.exists(state_path):
            self.st.update(json.load(open(state_path)))
            self.st["last_change"] = time.time()        # a restarted scheduler re-measures from scratch
        self.util = collections.deque()

    def save(self):
        try:
            with open(self.path + ".tmp", "w") as f:
                json.dump(self.st, f, indent=1)
            os.replace(self.path + ".tmp", self.path)
        except OSError:
            pass

    def changed(self):
        """our GPU job set changed (launch / exit): concurrency windows restart."""
        self.st["last_change"] = time.time(); self.st["degraded_windows"] = []

    def progress(self):
        self.st["last_progress"] = time.time()

    def check_degraded(self, trainings, n_gpu):
        """trainings: list of tput paths of running trainings. Returns True when the slowdown is sustained."""
        now = time.time()
        t_from = max(self.st["last_change"] + GRACE_S, now - WINDOW_S)
        if now - t_from < WINDOW_S or not trainings:
            return False
        dw = self.st["degraded_windows"]
        if dw and now - dw[-1]["t"] < WINDOW_S:              # windows do not overlap
            return False
        ratios = [r / base(n_gpu) for r in (rate(p, t_from, now) for p in trainings) if r is not None]
        if not ratios:
            return False
        med = sorted(ratios)[len(ratios) // 2]
        rec = dict(t=now, n_gpu=n_gpu, median_ratio=round(med, 2), ratios=[round(x, 2) for x in ratios], base=round(base(n_gpu), 3))
        if med > DEGRADE_X:
            dw.append(rec); self.log(f"throughput window degraded: {rec}")
        else:
            if dw:
                self.log(f"throughput window normal again: {rec}")
            self.st["degraded_windows"] = []
            self.st.setdefault("normal_windows", []).append(rec)
            self.st["normal_windows"] = self.st["normal_windows"][-20:]
        self.save()
        return len(self.st["degraded_windows"]) >= 2

    def pause(self, reason):
        k = self.st["n_pauses"]
        cd = COOLDOWN_S[min(k, len(COOLDOWN_S) - 1)]
        self.st.update(mode="paused", paused_at=time.time(), cooldown_until=time.time() + cd, n_pauses=k + 1, degraded_windows=[])
        self.st["history"].append(dict(event="pause", at=time.strftime("%Y-%m-%d %H:%M:%S"), reason=reason, cooldown_s=cd))
        self.util.clear(); self.save()
        self.log(f"PAUSE #{k + 1} ({reason}); cooldown {cd / 60:.0f} min")

    def sample_util(self, ours_on_gpu):
        if ours_on_gpu:
            self.util.clear(); return
        u = gpu_util()
        if u is not None:
            self.util.append((time.time(), u))
        while self.util and time.time() - self.util[0][0] > RESUME_WIN_S:
            self.util.popleft()

    def may_resume(self):
        now = time.time()
        if now < self.st["cooldown_until"] or len(self.util) < 2:
            return False
        span = self.util[-1][0] - self.util[0][0]
        if span < 0.8 * RESUME_WIN_S:
            return False
        mean = sum(u for _, u in self.util) / len(self.util)
        if mean > RESUME_UTIL_PCT:
            return False
        self.st.update(mode="run", paused_at=None)
        self.st["history"].append(dict(event="resume", at=time.strftime("%Y-%m-%d %H:%M:%S"), others_util_mean=round(mean, 1)))
        self.changed(); self.save()
        self.log(f"RESUME: other users' mean utilisation {mean:.0f}% over {span / 60:.0f} min")
        return True

    def stalled(self):
        return time.time() - self.st["last_progress"] > STALL_S
