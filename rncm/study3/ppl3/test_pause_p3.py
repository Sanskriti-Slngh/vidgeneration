"""Tests for the PPL-3 pause / resume mechanism (user approval 2026-12-28, safeguards 4-6).

L  (CPU, temporary ledger; no GPU use)
   L1 concurrent writers + aggressive readers: 6 processes open a Job and tick (forced) 40 times while 3 readers call
      _load / total in a tight loop: every process exits 0, the ledger parses, has 6 done jobs, union = max - min.
   L2 interruption: a writer is killed (taskkill /F) mid-run, a stale lock file and a stale .tmp are left behind; the
      next writer still succeeds and the ledger stays parseable; the killed job's last tick is kept.
   L3 reader during a mid-replace state (ledger missing, .tmp present) waits instead of returning an empty ledger.
R  (GPU, the real PPL-3 ledger, counted): resume equivalence from a COPY of the real LAT40SG_s40 checkpoint (step 4000,
   quantized phase, after warm-up). Steps 4001-4040 of the real recipe (--videos 240000, so the same LR schedule):
      A   uninterrupted, A2 a second uninterrupted run (GPU non-determinism floor),
      B   pause after step 4020 via the production pause path (full checkpoint, exit 5), 60 s with no process, resume.
   R1 B's checkpoint: step 4020, scheduler last_epoch 4020, AdamW state step 4020 for every parameter, GradScaler state,
      RNG state (torch CPU / CUDA, python, numpy, data stream), compute counter.
   R2 per-step trace: data fingerprint, RNG fingerprint, lr of every step 4001-4040 bitwise equal in A and B (training
      data position, random-number states, LR schedule, global step continue exactly across the pause).
   R3 final parameters / losses: B - A within the A2 - A non-determinism floor (x 3); bitwise if A == A2 bitwise.
   R4 ledger: one entry per process (A, A2, B pre-pause, B resumed) with hours > 0; no entry covers B's 60 s gap.
   R5 the resumed workers report ledger RETRY_VERSION 2.
Writes results/s3/ppl3/tests_pause_p3.json. usage: venv python rncm/study3/ppl3/test_pause_p3.py [L|R|all]
"""
import json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(os.path.dirname(HERE))
PY = sys.executable
OUT = os.path.join(RNCM, "results", "s3", "ppl3", "tests_pause_p3.json")
R = json.load(open(OUT)) if os.path.exists(OUT) else {}

# The writers load a stub `torch` (ledger.Job only calls torch.cuda.is_available()): the ledger I/O under test is pure
# Python, while torch on this VM's CPU path crashes intermittently (access violation; REVIEW_RESPONSE.md), which a first
# run of L1 hit inside time.sleep of the lock loop (all 6 writers, exit 3221225477; readers fine).
WRITER = r'''
import os, sys, time, types
sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
sys.path.insert(0, sys.argv[1]); import ledger
j = ledger.Job("test writer " + sys.argv[2], mem_gib=1.0)
for k in range(int(sys.argv[3])):
    time.sleep(float(sys.argv[4])); j.tick(force=True)
j.close()
'''
READER = r'''
import os, sys, time
sys.path.insert(0, sys.argv[1]); import ledger
t = time.time(); n = 0
while time.time() - t < float(sys.argv[2]):
    d = ledger._load(); ledger.total(); n += 1
print(n)
'''


def save():
    json.dump(R, open(OUT, "w"), indent=1)


def test_L():
    tmp = tempfile.mkdtemp(prefix="ledgertest_")
    led = os.path.join(tmp, "ledger.json")
    env = dict(os.environ, RNCM_LEDGER=led, RNCM_LEDGER_CAP="100", CUDA_VISIBLE_DEVICES="-1")
    tools = os.path.join(RNCM, "tools")
    w = os.path.join(tmp, "w.py"); open(w, "w").write(WRITER)
    r = os.path.join(tmp, "r.py"); open(r, "w").write(READER)
    res = {}
    # L1
    writers = [subprocess.Popen([PY, w, tools, str(i), "40", "0.02"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for i in range(6)]
    readers = [subprocess.Popen([PY, r, tools, "25"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(3)]
    wo = [p.communicate() + (p.returncode,) for p in writers]
    ro = [p.communicate() + (p.returncode,) for p in readers]
    d = json.load(open(led))
    iv = sorted((j["t0"], j["t1"]) for j in d["jobs"]); un, cur = 0.0, None     # union recomputed independently
    for a, b in iv:
        if cur is None or a > cur[1]:
            un += (cur[1] - cur[0]) if cur else 0.0; cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    span = (un + cur[1] - cur[0]) / 3600
    res["L1"] = dict(writer_rc=[x[2] for x in wo], reader_rc=[x[2] for x in ro], reader_loads=[x[0].strip() for x in ro],
                     errors=[x[1][-300:] for x in wo + ro if x[2] != 0], n_jobs=len(d["jobs"]), all_done=all(j["done"] for j in d["jobs"]),
                     union_h=d["total_h"], union_recomputed_h=round(span, 4), ticks_per_job=[j["hours"] for j in d["jobs"]])
    res["L1"]["pass"] = (all(x[2] == 0 for x in wo + ro) and len(d["jobs"]) == 6 and res["L1"]["all_done"]
                         and abs(d["total_h"] - span) < 2e-4)
    # L2: kill a writer mid-run, leave a stale lock and a stale .tmp
    p = subprocess.Popen([PY, w, tools, "killed", "1000", "0.05"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(25)
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True); p.wait()
    open(led + ".lock", "w").write("stale"); old = time.time() - 60; os.utime(led + ".lock", (old, old))
    open(led + ".tmp", "w").write("{ torn")
    q = subprocess.run([PY, w, tools, "after-kill", "3", "0.01"], env=env, capture_output=True, text=True, timeout=300)
    d = json.load(open(led))
    k = [j for j in d["jobs"] if j["label"] == "test writer killed"]
    res["L2"] = dict(rc_after=q.returncode, err=q.stderr[-300:], killed_entry=k[0] if k else None,
                     after_done=any(j["label"] == "test writer after-kill" and j["done"] for j in d["jobs"]), n_jobs=len(d["jobs"]))
    res["L2"]["pass"] = q.returncode == 0 and bool(k) and k[0]["hours"] > 0 and not k[0]["done"] and res["L2"]["after_done"]
    # L3: mid-replace state
    shutil.move(led, led + ".hold"); shutil.copy(led + ".hold", led + ".tmp")
    rd = subprocess.Popen([PY, "-c", f"import sys;sys.path.insert(0,{tools!r});import ledger,time;t=time.time();d=ledger._load();print(len(d['jobs']),round(time.time()-t,2))"],
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(6); shutil.move(led + ".hold", led); os.remove(led + ".tmp")
    o, e = rd.communicate(timeout=120)
    n_seen = int(o.split()[0]) if o.strip() else -1
    res["L3"] = dict(jobs_seen=n_seen, waited_s=float(o.split()[1]) if o.strip() else None, expected=len(json.load(open(led))["jobs"]), err=e[-300:])
    res["L3"]["pass"] = n_seen == res["L3"]["expected"]
    shutil.rmtree(tmp, ignore_errors=True)
    R["L"] = res; save()
    return all(v["pass"] for v in res.values())


SRC = os.path.join(RNCM, "runs", "s3", "ppl3", "gen_LAT40SG_s40", "ckpt.pt")
ARGS = ["--arm", "lat40", "--seed", "40", "--prior_path", "blocked", "--stop_videos", str(4040 * 32)]


def launch(name, extra_env, logf):
    env = dict(os.environ, RNCM_STEP_TRACE=os.path.join(RNCM, "runs", "s3", "ppl3", f"gen_{name}", "trace.jsonl"), **extra_env)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return subprocess.Popen([PY, "-u", os.path.join(HERE, "p3train.py"), "--name", name] + ARGS, cwd=RNCM, env=env,
                            stdout=open(logf, "a"), stderr=subprocess.STDOUT)


def trace(name):
    return [json.loads(l) for l in open(os.path.join(RNCM, "runs", "s3", "ppl3", f"gen_{name}", "trace.jsonl"))]


def test_R():
    import torch
    sys.path.insert(0, os.path.join(RNCM, "tools")); sys.path.insert(0, HERE)
    import p3common  # noqa: F401  (PPL-3 ledger env)
    import ledger
    res = {}
    names = ["rtA", "rtA2", "rtB"]
    for nm in names:
        d = os.path.join(RNCM, "runs", "s3", "ppl3", f"gen_{nm}")
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        shutil.copy(SRC, os.path.join(d, "ckpt.pt"))
    logs = {nm: os.path.join(RNCM, "runs", "s3", "ppl3", f"test_{nm}.log") for nm in names}
    for f in logs.values():
        open(f, "w").close()
    n_led0 = len(ledger._load()["jobs"])
    t_start = time.time()
    pa = launch("rtA", {}, logs["rtA"]); pa2 = launch("rtA2", {}, logs["rtA2"])
    pb = launch("rtB", {"RNCM_PAUSE_AFTER_STEP": "4020"}, logs["rtB"])
    rcb1 = pb.wait(); t_b1 = time.time()
    ckB = torch.load(os.path.join(RNCM, "runs", "s3", "ppl3", "gen_rtB", "ckpt.pt"), map_location="cpu", weights_only=False)
    opt_steps = sorted({float(v["step"]) for v in ckB["opt"]["state"].values()})
    res["R1"] = dict(exit_code=rcb1, step=ckB["step"], sched_last_epoch=ckB["sched"]["last_epoch"], adam_steps=opt_steps,
                     n_adam_states=len(ckB["opt"]["state"]), scaler=ckB["scaler"], rng_keys=sorted(ckB["rng"]),
                     rng_streams=sorted(ckB["rng"]["streams"]), compute=ckB["compute"])
    res["R1"]["pass"] = (rcb1 == 5 and ckB["step"] == 4020 and ckB["sched"]["last_epoch"] == 4020 and opt_steps == [4020.0]
                         and res["R1"]["n_adam_states"] > 0 and set(res["R1"]["rng_keys"]) >= {"torch_cpu", "torch_cuda", "py", "np_global", "streams"}
                         and res["R1"]["rng_streams"] == ["src"])
    time.sleep(60)                                       # B holds no process: this gap must not be counted
    t_b2 = time.time()
    pb = launch("rtB", {}, logs["rtB"])
    rca, rca2, rcb2 = pa.wait(), pa2.wait(), pb.wait()
    tA, tA2, tB = trace("rtA"), trace("rtA2"), trace("rtB")
    steps = list(range(4001, 4041))
    idx = lambda t: {r["step"]: r for r in t}
    iA, iA2, iB = idx(tA), idx(tA2), idx(tB)
    same = lambda i, j, k: all(i[s][k] == j[s][k] for s in steps)
    res["R2"] = dict(steps_A=sorted(iA) == steps, steps_B=sorted(iB) == steps, data_AB=same(iA, iB, "data"), rng_AB=same(iA, iB, "rng"),
                     lr_AB=same(iA, iB, "lr"), data_AA2=same(iA, iA2, "data"), lr_values=[iA[4001]["lr"], iA[4021]["lr"], iA[4040]["lr"]])
    res["R2"]["pass"] = all(res["R2"][k] for k in ("steps_A", "steps_B", "data_AB", "rng_AB", "lr_AB"))
    g = {nm: torch.load(os.path.join(RNCM, "runs", "s3", "ppl3", f"gen_{nm}", "gen_stop.pt"), map_location="cpu") for nm in names}

    def pdiff(x, y):
        num = max((x[k].float() - y[k].float()).abs().max().item() for k in x if x[k].is_floating_point())
        den = max(x[k].float().abs().max().item() for k in x if x[k].is_floating_point())
        return num / den
    lossd = lambda i, j: max(abs(i[s]["loss"] - j[s]["loss"]) for s in steps)
    d_aa2, d_ab = pdiff(g["rtA"], g["rtA2"]), pdiff(g["rtA"], g["rtB"])
    l_aa2, l_ab = lossd(iA, iA2), lossd(iA, iB)
    bitwise_floor = d_aa2 == 0.0
    res["R3"] = dict(rc=[rca, rca2, rcb2], param_rel_AA2=d_aa2, param_rel_AB=d_ab, loss_maxabs_AA2=l_aa2, loss_maxabs_AB=l_ab,
                     A_A2_bitwise=bitwise_floor, loss_first_after_resume=dict(A=iA[4021]["loss"], A2=iA2[4021]["loss"], B=iB[4021]["loss"]))
    res["R3"]["pass"] = ([rca, rca2, rcb2] == [0, 0, 0] and
                         ((d_ab == 0.0) if bitwise_floor else (d_ab <= 3 * d_aa2 + 1e-7 and l_ab <= 3 * l_aa2 + 1e-4)))
    jobs = ledger._load()["jobs"][n_led0:]
    mine = [j for j in jobs if any(nm in j["label"] for nm in names) and j["t0"] >= t_start - 5]
    by = {nm: [j for j in mine if j["label"].endswith(" " + nm)] for nm in names}
    covered = [j for j in ledger._load()["jobs"] if j["t0"] < t_b2 - 2 and j["t1"] > t_b1 + 2 and j["t1"] - j["t0"] > 0]
    # A / A2 legitimately run during B's gap; the gap rule: no entry of B (process or supervisor) covers it
    covered_B = [j for j in covered if "rtB" in j["label"]]
    res["R4"] = dict(entries={nm: [dict(label=j["label"], hours=j["hours"], done=j["done"]) for j in v] for nm, v in by.items()},
                     gap_s=round(t_b2 - t_b1, 1), B_entries_covering_gap=len(covered_B), test_union_h=round(ledger._union_h(mine), 4))
    res["R4"]["pass"] = (len(by["rtA"]) == 1 and len(by["rtA2"]) == 1 and len(by["rtB"]) == 2 and all(j["hours"] > 0 for j in mine)
                         and all(j["done"] for j in mine) and not covered_B)
    lb = open(logs["rtB"]).read()
    res["R5"] = dict(retry_lines=lb.count("ledger RETRY_VERSION 2"), resumed_lines=lb.count("resumed at"), pause_line="pause requested" in lb)
    res["R5"]["pass"] = res["R5"]["retry_lines"] == 2 and res["R5"]["resumed_lines"] == 2 and res["R5"]["pause_line"]
    R["R"] = res; save()
    return all(v["pass"] for v in res.values())


def test_C():
    """controller decisions on a simulated clock (CPU): normal throughput never pauses; a 5 x slowdown pauses only after
    two non-overlapping degraded windows; nothing is measured within GRACE_S of a change in our job set; resume waits for
    the cooldown and for low other-user utilisation; a second pause doubles the cooldown; stall after 6 h."""
    sys.path.insert(0, HERE)
    import pausectl as PC
    tmp = tempfile.mkdtemp(prefix="ctltest_")
    clock = [1_000_000.0]
    PC.time.time = lambda: clock[0]
    util = [95.0]
    PC.gpu_util = lambda: util[0]
    tp = os.path.join(tmp, "tput.jsonl")
    ctl = PC.Controller(os.path.join(tmp, "st.json"), lambda m: None)
    res = {}
    step = [0]

    def run(seconds, s_per_step, n_gpu, pid=1):
        decided = False
        for _ in range(int(seconds // 30)):
            clock[0] += 30
            step[0] += 30 / s_per_step
            with open(tp, "a") as f:
                f.write(json.dumps(dict(t=clock[0], step=int(step[0]), pid=pid)) + "\n")
            decided |= ctl.check_degraded([tp], n_gpu)
        return decided
    ctl.changed()
    res["normal_4"] = not run(3600, 0.95, 4)                      # 1.04 x base(4): never
    res["eval_mix_2"] = not run(3600, 1.3, 2)                     # 2.2 x base(2) (own evaluation load): never
    ctl.changed()
    res["grace"] = not run(GR := PC.GRACE_S + PC.WINDOW_S - 60, 5.0, 4)   # slow, but the window is not yet complete
    res["two_windows"] = run(2 * PC.WINDOW_S + 60, 5.0, 4)        # 5.3 x: sustained
    ctl.pause("test"); c1 = ctl.st["cooldown_until"] - clock[0]
    ctl.sample_util(False); clock[0] += 60
    res["no_resume_in_cooldown"] = not ctl.may_resume()
    for _ in range(int(c1 // 30) + 1):
        clock[0] += 30; ctl.sample_util(False)
    res["no_resume_busy"] = not ctl.may_resume()                  # others at 95 %
    util[0] = 5.0
    ok = False
    for _ in range(40):
        clock[0] += 30; ctl.sample_util(False); ok |= ctl.may_resume()
        if ok:
            break
    res["resume_when_idle"] = ok and ctl.st["mode"] == "run"
    ctl.pause("test2"); res["cooldown_doubles"] = abs((ctl.st["cooldown_until"] - clock[0]) - 2 * c1) < 1
    res["cooldowns_s"] = [c1, ctl.st["cooldown_until"] - clock[0]]
    ctl.progress(); clock[0] += 6 * 3600 + 1
    res["stall_6h"] = ctl.stalled()
    shutil.rmtree(tmp, ignore_errors=True)
    passed = all(v for k, v in res.items() if k != "cooldowns_s")
    R["C"] = dict(res, **{"pass": passed}); save()
    return passed


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "C":
        ok = test_C(); print("C", json.dumps(R["C"]), flush=True)
        R["all_pass_C"] = bool(ok); save(); print("ALL PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    ok = True
    if which in ("L", "all"):
        ok &= test_L(); print("L", json.dumps({k: v["pass"] for k, v in R["L"].items()}), flush=True)
    if which in ("R", "all"):
        ok &= test_R(); print("R", json.dumps({k: v["pass"] for k, v in R["R"].items()}), flush=True)
    R["all_pass_" + which] = bool(ok); R["at_" + which] = time.strftime("%Y-%m-%d %H:%M:%S"); save()
    print("ALL PASS" if ok else "FAIL", flush=True)
