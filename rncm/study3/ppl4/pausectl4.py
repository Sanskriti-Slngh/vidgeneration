"""PPL-4 pause / resume controller (PROTOCOL_PPL4.md §5): PPL-3's pausectl.Controller (user-approved 2026-12-28; rules,
windows and cooldowns unchanged) extended to CPU-induced slowdowns, as the PPL-4 approval asks.

PAUSE stays a THROUGHPUT rule (never CPU utilisation alone): two consecutive non-overlapping 10-min windows in which
the median over our running trainings of measured s/step / base(n) > DEGRADE_X (2.5). base(n) is re-measured for
PPL-4's workers (2 CPU threads each) by the pre-launch profile: BASE_1 at n = 1, BASE_N at n = N_PROF, linear between
(and extrapolated above N_PROF with the same slope).
ATTRIBUTION (recorded with every window, degraded or normal): machine CPU utilisation mean over the window (Win32
GetSystemTimes, all processes), our trainings' data-time fraction (time inside the CPU simulator / wall time, from
gen_<name>/dtime.jsonl), other GPU load is not separable while we run. A degraded window with CPU >= CPU_BUSY and a
data-time fraction >= 2 x its profiled value is labelled "cpu"; otherwise "gpu / other".
RESUME (only while none of our processes holds the GPU): after the cooldown (20, 40, 80, 120 min), other users' mean GPU
utilisation <= 30% AND machine CPU utilisation mean <= CPU_RESUME over the last 10 min (>= 80% of it sampled). While we
hold nothing, machine CPU = other users' CPU load (plus this scheduler, negligible).
"""
import collections, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ppl3"))
sys.path.insert(0, HERE)
import pausectl as PC  # noqa: E402
import resmon  # noqa: E402

# set from the pre-launch profile (results/s3/ppl4/profile.json) BEFORE launch; operational, not scientific
PROFILE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "s3", "ppl4", "profile.json")
CPU_BUSY, CPU_RESUME = 0.85, 0.75


def _profile():
    if not os.path.exists(PROFILE):
        return None
    return json.load(open(PROFILE))


class Controller(PC.Controller):
    def __init__(self, state_path, log):
        super().__init__(state_path, log)
        pr = _profile()
        assert pr is not None and "base_1" in pr and "base_n" in pr, "run the PPL-4 profile first (profile.json)"
        self.b1, self.bn, self.nprof = pr["base_1"], pr["base_n"], pr["n_prof"]
        self.dfrac_prof = pr.get("data_frac", {})
        self.meter = resmon.CpuMeter()
        self.cpu = collections.deque()

    def base(self, n):
        slope = (self.bn - self.b1) / max(1, self.nprof - 1)
        return self.b1 + max(0, n - 1) * slope

    def _cpu_sample(self):
        self.cpu.append((time.time(), self.meter.util()))
        while self.cpu and time.time() - self.cpu[0][0] > PC.WINDOW_S:
            self.cpu.popleft()

    def _cpu_mean(self, t_from):
        v = [u for t, u in self.cpu if t >= t_from]
        return sum(v) / len(v) if v else None

    @staticmethod
    def _dfrac(tput_path, t_from, t_to):
        p = os.path.join(os.path.dirname(tput_path), "dtime.jsonl")
        if not os.path.exists(p):
            return None
        rows = []
        for line in open(p):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        if not rows:
            return None
        pid = rows[-1]["pid"]
        rows = [r for r in rows if r["pid"] == pid and t_from <= r["t"] <= t_to]
        if len(rows) < 2 or rows[-1]["t"] <= rows[0]["t"]:
            return None
        return (rows[-1]["data_sec"] - rows[0]["data_sec"]) / (rows[-1]["t"] - rows[0]["t"])

    def check_degraded(self, trainings, n_gpu):
        self._cpu_sample()
        now = time.time()
        t_from = max(self.st["last_change"] + PC.GRACE_S, now - PC.WINDOW_S)
        if now - t_from < PC.WINDOW_S or not trainings:
            return False
        dw = self.st["degraded_windows"]
        if dw and now - dw[-1]["t"] < PC.WINDOW_S:
            return False
        ratios = [r / self.base(n_gpu) for r in (PC.rate(p, t_from, now) for p in trainings) if r is not None]
        if not ratios:
            return False
        med = sorted(ratios)[len(ratios) // 2]
        cpu = self._cpu_mean(t_from)
        dfr = [x for x in (self._dfrac(p, t_from, now) for p in trainings) if x is not None]
        dfm = sorted(dfr)[len(dfr) // 2] if dfr else None
        dprof = self.dfrac_prof.get(str(n_gpu)) or self.dfrac_prof.get(str(min(self.nprof, max(1, n_gpu))))
        cause = ("cpu" if (cpu is not None and cpu >= CPU_BUSY and dfm is not None and dprof and dfm >= 2 * dprof) else "gpu / other")
        rec = dict(t=now, n_gpu=n_gpu, median_ratio=round(med, 2), ratios=[round(x, 2) for x in ratios], base=round(self.base(n_gpu), 3),
                   cpu_mean=None if cpu is None else round(cpu, 3), data_frac_median=None if dfm is None else round(dfm, 3),
                   data_frac_profile=dprof, attributed=cause if med > PC.DEGRADE_X else None)
        if med > PC.DEGRADE_X:
            dw.append(rec); self.log(f"throughput window degraded: {rec}")
        else:
            if dw:
                self.log(f"throughput window normal again: {rec}")
            self.st["degraded_windows"] = []
            self.st.setdefault("normal_windows", []).append(rec)
            self.st["normal_windows"] = self.st["normal_windows"][-40:]
        self.save()
        return len(self.st["degraded_windows"]) >= 2

    def sample_util(self, ours_on_gpu):
        self._cpu_sample()
        super().sample_util(ours_on_gpu)
        if ours_on_gpu:
            self.cpu.clear()

    def may_resume(self):
        now = time.time()
        if now < self.st["cooldown_until"] or len(self.cpu) < 2:
            return False
        span = self.cpu[-1][0] - self.cpu[0][0]
        if span < 0.8 * PC.RESUME_WIN_S:
            return False
        cpu = sum(u for _, u in self.cpu) / len(self.cpu)
        if cpu > CPU_RESUME:
            return False
        ok = super().may_resume()
        if ok:
            self.st["history"][-1]["machine_cpu_mean"] = round(cpu, 3); self.save()
            self.log(f"RESUME: machine CPU mean {cpu:.2f} over {span / 60:.0f} min")
        return ok
