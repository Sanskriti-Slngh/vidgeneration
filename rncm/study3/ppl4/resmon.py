"""Shared-machine resource sampling for PPL-4 (PROTOCOL_PPL4.md §5): machine CPU utilisation (Win32 GetSystemTimes),
RAM (GlobalMemoryStatusEx), GPU utilisation / memory and per-process GPU memory (nvidia-smi), disk free space; no
psutil on this machine. Read-only: it observes, it never touches any process.
usage (sampler): venv python rncm/study3/ppl4/resmon.py OUT.jsonl SECONDS INTERVAL"""
import ctypes, json, os, shutil, subprocess, sys, time
from ctypes import wintypes


class FT(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]


def _ft(x):
    return (x.hi << 32) | x.lo


def cpu_times():
    i, k, u = FT(), FT(), FT()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    return _ft(i), _ft(k), _ft(u)          # kernel time includes idle time


class MEM(ctypes.Structure):
    _fields_ = [("len", wintypes.DWORD), ("load", wintypes.DWORD), ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                ("ae", ctypes.c_ulonglong)]


def ram_gb():
    m = MEM(); m.len = ctypes.sizeof(MEM)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.total / 2 ** 30, m.avail / 2 ** 30


class CpuMeter:
    def __init__(self):
        self.last = cpu_times()

    def util(self):
        """machine-wide CPU utilisation (0..1) since the previous call."""
        now = cpu_times()
        di, dk, du = (a - b for a, b in zip(now, self.last))
        self.last = now
        tot = dk + du
        return max(0.0, min(1.0, (tot - di) / tot)) if tot > 0 else 0.0


def gpu():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        apps = {}
        for ln in a:
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 2 and p[0].isdigit():
                apps[int(p[0])] = float(p[1]) if p[1].replace(".", "").isdigit() else None
        num = lambda x: float(x.strip().strip("[]").split()[0]) if x.strip().strip("[]").split() and x.strip().strip("[]").split()[0].replace(".", "").isdigit() else None
        return dict(util=num(o[0]), mem_used_mib=num(o[1]), mem_total_mib=num(o[2]), apps=apps, raw=",".join(o)[:80])
    except Exception as e:                                 # noqa: BLE001
        return dict(error=str(e)[:100])


def sample(meter, root="I:\\"):
    tot, av = ram_gb()
    du = shutil.disk_usage(root)
    return dict(t=round(time.time(), 2), cpu=round(meter.util(), 4), ncpu=os.cpu_count(), ram_total_gb=round(tot, 2),
                ram_avail_gb=round(av, 2), disk_free_gb=round(du.free / 2 ** 30, 1), gpu=gpu())


def main():
    out, secs, iv = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    m = CpuMeter(); time.sleep(1.0)
    t_end = time.time() + secs
    with open(out, "a") as f:
        while time.time() < t_end:
            f.write(json.dumps(sample(m)) + "\n"); f.flush()
            time.sleep(iv)


if __name__ == "__main__":
    main()
