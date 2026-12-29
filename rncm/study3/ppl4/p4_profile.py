"""PPL-4 pre-launch resource profile (PROTOCOL_PPL4.md §5). GPU, ~10 min; PPL-4 ledger (each worker opens its own job).

Runs p4train --profile_steps 160 (the SS cell: the most work per step; nothing is saved) with N = 1, 3, 4 concurrent
workers (2 CPU threads each), with resmon sampling machine CPU, RAM, GPU utilisation and memory every 5 s. Per N:
median s/step after step 10 (train_p2's profile measure), data-time fraction (time in the CPU simulator / wall time,
dtime.jsonl), peak GPU memory used on the device, mean machine CPU, aggregate throughput N / (s/step).

Concurrency rule (fixed here, before the profile runs): MAX_GPU = the N in {1, 3, 4} with the highest aggregate
throughput among those that (i) leave >= 4 GiB of the device free at their peak with the other users' current use,
(ii) keep the machine CPU mean <= 0.75, and (iii) keep the data-time fraction <= 2 x its N = 1 value (no CPU starvation
of the GPU); MAX_GPU counts our evaluations too. Ties go to the smaller N. If no N > 1 qualifies, MAX_GPU = 1.
Writes results/s3/ppl4/profile.json (base_1, base_n, n_prof for pausectl4; max_gpu for p4_sched).
usage: venv python rncm/study3/ppl4/p4_profile.py"""
import json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4common as Q  # noqa: E402
import resmon  # noqa: E402
PY = sys.executable
STEPS = 160
NS = (1, 3, 4)


def run(n):
    names = [f"prof_n{n}_{i}" for i in range(n)]
    for nm in names:
        shutil.rmtree(os.path.join(Q.RUNS, f"gen_{nm}"), ignore_errors=True)
    env = dict(os.environ); env.pop("CUDA_VISIBLE_DEVICES", None)
    m = resmon.CpuMeter(); time.sleep(1)
    pre = resmon.sample(m)
    procs = [subprocess.Popen([PY, "-u", os.path.join(HERE, "p4train.py"), "--select", "sample", "--target", "soft", "--name", nm,
                               "--seed", "40", "--profile_steps", str(STEPS)], cwd=Q.C.RNCM, env=env,
                              stdout=open(os.path.join(Q.RUNS, f"{nm}.log"), "w"), stderr=subprocess.STDOUT) for nm in names]
    samples = []
    while any(p.poll() is None for p in procs):
        time.sleep(5); samples.append(resmon.sample(m))
    rcs = [p.returncode for p in procs]
    res = []
    for nm in names:
        pr = [json.loads(l) for l in open(os.path.join(Q.RUNS, f"gen_{nm}", "profile.jsonl"))]
        dt = [json.loads(l) for l in open(os.path.join(Q.RUNS, f"gen_{nm}", "dtime.jsonl"))]
        # data-time fraction over the steady part (calls 25..STEPS): delta data_sec / delta wall
        a, b = dt[0], dt[-1]
        res.append(dict(s_per_step=pr[-1]["sec_per_step_median_after10"], max_mem_gb=pr[-1]["max_mem_gb"],
                        data_frac=(b["data_sec"] - a["data_sec"]) / max(1e-9, b["t"] - a["t"]), data_sec_per_call=b["data_sec"] / b["calls"]))
    busy = [s for s in samples if s["gpu"].get("util") is not None and s["gpu"]["util"] > 50]
    med = lambda v: sorted(v)[len(v) // 2]
    return dict(n=n, rc=rcs, s_per_step_median=med([r["s_per_step"] for r in res]), workers=res,
                data_frac_median=med([r["data_frac"] for r in res]),
                cpu_mean_busy=sum(s["cpu"] for s in busy) / len(busy) if busy else None,
                gpu_util_mean_busy=sum(s["gpu"]["util"] for s in busy) / len(busy) if busy else None,
                gpu_mem_peak_mib=max(s["gpu"].get("mem_used_mib", 0) for s in samples) if samples else None,
                gpu_mem_before_mib=pre["gpu"].get("mem_used_mib"), ram_avail_min_gb=min(s["ram_avail_gb"] for s in samples) if samples else None,
                aggregate_steps_per_s=n / med([r["s_per_step"] for r in res]), pre=pre)


def main():
    job_t0 = time.time()
    out = dict(steps=STEPS, threads=Q.THREADS, at=time.strftime("%Y-%m-%d %H:%M:%S"), runs={})
    for n in NS:
        r = run(n); out["runs"][str(n)] = r
        print(json.dumps({k: v for k, v in r.items() if k not in ("workers", "pre")}), flush=True)
    r1 = out["runs"]["1"]
    total = 24576.0
    ok = {}
    for n in NS:
        r = out["runs"][str(n)]
        others = r["gpu_mem_before_mib"] or 0.0
        ok[n] = dict(mem=(r["gpu_mem_peak_mib"] or total) <= total - 4096, cpu=(r["cpu_mean_busy"] or 1.0) <= 0.75,
                     data=r["data_frac_median"] <= 2 * r1["data_frac_median"] + 1e-9, all_rc0=all(x == 0 for x in r["rc"]), others_before_mib=others)
    cand = [n for n in NS if all(v for k, v in ok[n].items() if k != "others_before_mib")]
    best = max(cand, key=lambda n: (round(out["runs"][str(n)]["aggregate_steps_per_s"], 3), -n)) if cand else 1
    out.update(rule_checks={str(k): v for k, v in ok.items()}, max_gpu=best, base_1=r1["s_per_step_median"],
               n_prof=max(NS), base_n=out["runs"][str(max(NS))]["s_per_step_median"],
               data_frac={str(n): out["runs"][str(n)]["data_frac_median"] for n in NS}, sec=round(time.time() - job_t0, 1))
    json.dump(out, open(os.path.join(Q.RES, "profile.json"), "w"), indent=1)
    print("MAX_GPU", best, json.dumps(out["rule_checks"]), flush=True)


if __name__ == "__main__":
    main()
