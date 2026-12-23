"""P3 pilot evaluation, following pilot/SETTINGS.md section 4-5."""
import json, time, sys, glob
from pathlib import Path
import numpy as np
import torch
import config as C
import world, tracker, model, sampler as S

import os
ROOT = Path(__file__).parent
OUT = ROOT / "pilot"
DRY = os.environ.get("P3_DRYRUN") == "1"
if DRY:   # code check only, on a small subset; results go to a separate folder and are not used
    C.N_TEST, C.N_INJECT = 32, 6
EV = OUT / ("dryrun" if DRY else "eval"); EV.mkdir(exist_ok=True)
dev = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(C.GPU_CAP_GIB / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
torch.backends.cuda.matmul.allow_tf32 = False
T0 = time.time()
TAU = json.loads((OUT / "p0_validation.json").read_text())["tracker"]["tau_rule"]["tau_R"]

ck = sorted(glob.glob(str(OUT / "checkpoints" / "step*.pt")))[-1]
sd = torch.load(ck, map_location=dev)
net = model.Net().to(dev); net.load_state_dict(sd["ema"]); net.eval()
R = dict(checkpoint=Path(ck).name, step=sd["step"], tau_R=TAU)


# ------------------------------------------------------------------ helpers
def same_concept(a, b):
    if a["pres"] != b["pres"]:
        return False
    if not a["pres"]:
        return True
    return (a["cat"] == b["cat"] and a["col"] == b["col"] and abs(a["x"] - b["x"]) <= C.TOL["x"]
            and abs(a["h0"] - b["h0"]) <= C.TOL["h0"] and abs(a["tr"] - b["tr"]) <= C.TOL["tr"]
            and tracker.e_agree(a["e"], a["h0"], b["e"], b["h0"])
            and abs(a["timp"] - b["timp"]) <= C.TOL["timp"] and abs(a["trest"] - b["trest"]) <= C.TOL["trest"])


def evaluate_state(st, cond_np):
    v01 = ((st.x[2] + 1) / 2).clamp(0, 1)
    trks = [tracker.track_video(v01[i:i + 128]) for i in range(0, v01.shape[0], 128)]
    trk = {k: np.concatenate([t[k] for t in trks]) for k in trks[0]}
    res = tracker.judge(trk, cond_np, TAU, dev)
    z = st.x[0].float().cpu().numpy()
    kc = world.k_checks(z, cond_np)
    l2c, _ = tracker.l2_concepts(st.x[1].float(), dev)
    zf = tracker.concept_fields(z)
    ci = world.condition_info(cond_np)
    ag_l2, ag_vid = [], []
    for b in range(len(res)):
        for s in range(2):
            if not ci["pres"][b, s] and not zf[b][s]["pres"]:
                continue
            ag_l2 += list(tracker.field_agreement(zf[b][s], l2c[b].get(s)).values())
            if s in res[b]["objs"] or not ci["pres"][b, s]:
                ag_vid += list(tracker.field_agreement(zf[b][s], res[b]["objs"].get(s)).values())
    return dict(res=res, kc=kc, l2c=l2c, zf=zf, agree_l2=float(np.mean(ag_l2)) if ag_l2 else None,
                agree_vid=float(np.mean(ag_vid)) if ag_vid else None,
                video_u8=(v01.permute(0, 2, 3, 4, 1) * 255).round().byte().cpu().numpy())


def summarize(ev, idx=None):
    res = ev["res"] if idx is None else [ev["res"][i] for i in idx]
    n = len(res)
    reasons = {}
    for r in res:
        for f in set(r["fail"]):
            reasons[f] = reasons.get(f, 0) + 1
    E_parts = {}
    for r in res:
        for s, e in r["E_parts"].items():
            for k in ("fall", "impact", "bounce", "rest"):
                if e.get(k) is not None:
                    E_parts.setdefault(k, [0, 0]); E_parts[k][0] += bool(e[k]); E_parts[k][1] += 1
    kc = ev["kc"]["correct"] if idx is None else ev["kc"]["correct"][idx]
    return dict(n=n, readable=sum(r["R"] for r in res), adherent=sum(r["C"] for r in res),
                P_valid=sum(r["P"] is True for r in res), P_invalid=sum(r["P"] is False for r in res),
                P_undetermined=sum(r["P"] is None for r in res), E_complete=sum(r["E"] for r in res),
                success=sum(r["success"] for r in res),
                E_parts={k: f"{a}/{b}" for k, (a, b) in E_parts.items()},
                concept_slots_valid=f"{int(kc.sum())}/{kc.size}",
                fail_reasons=dict(sorted(reasons.items(), key=lambda x: -x[1])))


def succ(ev, idx=None):
    a = np.array([r["success"] for r in ev["res"]], float)
    return a if idx is None else a[idx]


def boot(a, b, n=10000, seed=0):
    d = a - b
    if len(d) == 0:
        return None
    g = np.random.default_rng(seed)
    bs = d[g.integers(0, len(d), (n, len(d)))].mean(1)
    return dict(diff=float(d.mean()), ci95=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], n=len(d))


def calls(log):
    return len(log)


def run_methods(cond, D, noise, include_joint_from=True):
    out, logs = {}, {}
    for name, fn in (("cascade", lambda lg: S.cascade_from(net, cond, D, noise, lg)),
                     ("revise", lambda lg: S.revise_from(net, cond, D, noise, lg, blind=False)),
                     ("blind", lambda lg: S.revise_from(net, cond, D, noise, lg, blind=True)),
                     ("joint_from_D", lambda lg: S.joint_from(net, cond, D, noise, lg))):
        if name == "joint_from_D" and not include_joint_from:
            continue
        lg = []
        out[name] = fn(lg); logs[name] = lg
    return out, logs


# ------------------------------------------------------------------ ordinary generation
rng = np.random.default_rng(C.TEST_SEED)
sc = world.sample_scenes(C.N_TEST, rng)
cond_np = world.encode_cond(sc)
cond = torch.from_numpy(cond_np).to(dev)
noise = S.make_noise(C.N_TEST, C.NOISE_SEED, dev)
L3_valid = torch.from_numpy(world.encode_concept(sc)).to(dev)

lgD = []
D = S.prefix(net, cond, noise, lgD)
finals, logs = run_methods(cond, D, noise)
lgJ = []; finals["joint"] = S.joint(net, cond, noise, lgJ); logs["joint"] = lgJ
lgO = []; finals["oracle_L3 (diagnostic)"] = S.oracle(net, cond, L3_valid, noise, lgO); logs["oracle_L3 (diagnostic)"] = lgO
R["calls"] = {"shared prefix (calls 1-12)": len(lgD)}
R["calls"].update({k: (len(v) + (len(lgD) if k in ("cascade", "revise", "blind") else 0)) for k, v in logs.items()})
R["calls"]["joint_from_D"] = f"{len(logs['joint_from_D'])} after D"
assert R["calls"]["cascade"] == R["calls"]["revise"] == R["calls"]["blind"] == R["calls"]["joint"] == 24
blind_calls = [c for c in logs["blind"] if c["blind"]]
R["blind_masked_calls"] = len(blind_calls)
for k, st in list(finals.items()):
    for t in st.x:
        assert torch.isfinite(t).all(), f"non-finite output in {k}"
print("generation done", time.time() - T0); sys.stdout.flush()

EVS = {k: evaluate_state(st, cond_np) for k, st in finals.items()}
for k, ev in EVS.items():
    np.save(EV / f"video_{k.split(' ')[0]}.npy", ev["video_u8"])
R["ordinary"] = {k: dict(summarize(ev), level_agreement_L3_vs_L2fit=ev["agree_l2"],
                         level_agreement_L3_vs_videofit=ev["agree_vid"]) for k, ev in EVS.items()}
sa = {k: succ(ev) for k, ev in EVS.items()}
R["paired_success_ci"] = {"revise - cascade": boot(sa["revise"], sa["cascade"]),
                          "revise - blind": boot(sa["revise"], sa["blind"]),
                          "joint - cascade": boot(sa["joint"], sa["cascade"]),
                          "joint_from_D - cascade": boot(sa["joint_from_D"], sa["cascade"])}
print("ordinary eval done", time.time() - T0); sys.stdout.flush()

# ------------------------------------------------------------------ state D: natural errors
zD = D.x[0].float().cpu().numpy()
kD = world.k_checks(zD, cond_np)
fD = tracker.concept_fields(zD)
l2D, _ = tracker.l2_concepts(D.x[1].float(), dev)
ci = world.condition_info(cond_np)
agreeD = np.ones((C.N_TEST, 2), bool)
for b in range(C.N_TEST):
    for s in range(2):
        if ci["pres"][b, s] or fD[b][s]["pres"]:
            agreeD[b, s] = all(tracker.field_agreement(fD[b][s], l2D[b].get(s)).values())
groupA = [(b, s) for b in range(C.N_TEST) for s in range(2) if not kD["correct"][b, s]]
groupB = [(b, s) for b in range(C.N_TEST) for s in range(2) if kD["correct"][b, s] and ci["pres"][b, s] and not agreeD[b, s]]
R["D_state"] = dict(slots=int(2 * C.N_TEST), K_incorrect=len(groupA),
                    K_fail_by_rule={k: int((~kD[k]).sum()) for k in ("K1", "K2", "K3", "K4", "K5")},
                    K_correct_but_disagrees_with_L2=len(groupB))

mets = ("cascade", "revise", "blind", "joint_from_D")


def concept_outcomes(fin_ev, slots, ref_fields):
    """For slots: classes relative to reference concepts (D)."""
    out = dict(valid=0, invalid=0, unchanged=0, valid_alternative=0)
    for b, s in slots:
        ok = bool(fin_ev["kc"]["correct"][b, s])
        if not ok:
            out["invalid"] += 1
        elif same_concept(fin_ev["zf"][b][s], ref_fields[b][s]):
            out["unchanged"] += 1; out["valid"] += 1
        else:
            out["valid_alternative"] += 1; out["valid"] += 1
    return out


EVS["cascade_D"] = EVS["cascade"]
nat = {}
correct_slots = [(b, s) for b in range(C.N_TEST) for s in range(2) if kD["correct"][b, s]]
for m in mets:
    ev = EVS[m]
    a = concept_outcomes(ev, groupA, fD)
    bgrp = concept_outcomes(ev, groupB, fD)
    c = concept_outcomes(ev, correct_slots, fD)
    clipsA = sorted({b for b, _ in groupA}); clipsB = sorted({b for b, _ in groupB})
    nat[m] = dict(groupA_incorrect_at_D=dict(n=len(groupA), corrected=a["valid"], still_invalid=a["invalid"]),
                  groupB_disagree_with_L2=dict(n=len(groupB), **bgrp),
                  correct_at_D=dict(n=len(correct_slots), corrupted=c["invalid"], changed_to_valid_alternative=c["valid_alternative"],
                                    unchanged=c["unchanged"]),
                  success_clips_groupA=f"{int(succ(ev, clipsA).sum())}/{len(clipsA)}" if clipsA else "0/0",
                  success_clips_groupB=f"{int(succ(ev, clipsB).sum())}/{len(clipsB)}" if clipsB else "0/0")
R["paired_natural"] = nat
print("natural paired done", time.time() - T0); sys.stdout.flush()

# ------------------------------------------------------------------ injected errors
base = [b for b in range(C.N_TEST) if kD["correct"][b].all() and agreeD[b].all()]
R["inject_base_pool_clips"] = len(base)
rngI = np.random.default_rng(C.INJECT_SEED)
d = world.decode_concept(zD)


def edited(kind):
    cands = []
    for b in base:
        for s in range(2):
            if not ci["pres"][b, s]:
                continue
            h0, tr, e = float(d["h0"][b, s]), float(d["tr"][b, s]), float(d["e"][b, s])
            ball = bool(ci["ball"][b, s])
            if kind == "I3":
                opts = [h0 + 3] * (h0 + 3 <= 16) + [h0 - 3] * (h0 - 3 >= 8)
                cands += [(b, s, "h0", o) for o in opts[:2]]
            elif kind == "I4":
                opts = [tr + 1.5] * (tr + 1.5 <= 2) + [tr - 1.5] * (tr - 1.5 >= 0)
                cands += [(b, s, "tr", o) for o in opts]
            elif kind == "I5" and ball:
                cands.append((b, s, "e", 0.40 if e >= 0.475 else 0.55))
    # one candidate per slot (random option), then sample N_INJECT slots
    per_slot = {}
    for c in cands:
        per_slot.setdefault((c[0], c[1]), []).append(c)
    keys = list(per_slot.keys())
    sel = rngI.choice(len(keys), size=min(C.N_INJECT, len(keys)), replace=False)
    out = []
    for i in sel:
        opts = per_slot[keys[i]]
        out.append(opts[rngI.integers(len(opts))])
    return out


def apply_edit(z, b, s, field, val, ball):
    z = z.copy()
    h0 = z[b, s, 7] * 4 + 12; tr = z[b, s, 8] + 1; e = z[b, s, 9] * 0.3 + 0.3
    if field == "h0": h0 = val
    if field == "tr": tr = val
    if field == "e": e = val
    e_used = max(e, 0) if ball else 0.0
    _, ti, trs = world.simulate(torch.tensor(h0), torch.tensor(tr), torch.tensor(e_used), C.G)
    z[b, s, 7] = (h0 - 12) / 4; z[b, s, 8] = tr - 1; z[b, s, 9] = (e - 0.3) / 0.3
    z[b, s, 10] = (float(ti) - 4) / 2; z[b, s, 11] = (float(trs) - 7.5) / 5.5
    return z


def run_injected(sel, zmod, x2mod, tag):
    idx = np.array([b for b, *_ in sel], dtype=np.int64)
    condI = cond[idx]; cnp = cond_np[idx]
    nz = S.sub_noise(noise, torch.from_numpy(idx).to(dev))
    DI = S.State(torch.from_numpy(zmod).to(dev), x2mod, nz["e1"].clone(), 0.0, 0.0, 1.0)
    fins, _ = run_methods(condI, DI, nz)
    return {m: evaluate_state(st, cnp) for m, st in fins.items()}, idx


INJ = {}
G5 = {}
for kind in ("I3", "I4", "I5"):
    sel = edited(kind)
    idx = np.array([b for b, *_ in sel], dtype=np.int64)
    if len(sel) == 0:
        INJ[kind] = dict(n=0, note="no eligible states")
        continue
    z0 = zD[idx].copy()
    z1 = z0.copy()
    for j, (b, s, field, val) in enumerate(sel):
        z1 = apply_edit(z1, j, s, field, val, bool(ci["ball"][b, s]))
    evs, _ = run_injected(sel, z1, D.x[1][torch.from_numpy(idx).to(dev)].clone(), kind)
    f0 = tracker.concept_fields(z0); f1 = tracker.concept_fields(z1)
    rec = {}
    for m, ev in evs.items():
        cls = dict(recovered=0, still_injected=0, valid_alternative=0, invalid=0)
        other_corrupt = 0; other_n = 0
        for j, (b, s, field, val) in enumerate(sel):
            fz = ev["zf"][j][s]
            if not ev["kc"]["correct"][j, s]:
                cls["invalid"] += 1
            elif same_concept(fz, f0[j][s]):
                cls["recovered"] += 1
            elif same_concept(fz, f1[j][s]):
                cls["still_injected"] += 1
            else:
                cls["valid_alternative"] += 1
            o = 1 - s
            if ci["pres"][b, o] or True:
                other_n += 1; other_corrupt += int(not ev["kc"]["correct"][j, o])
        sm = summarize(ev)
        rec[m] = dict(n=len(sel), **cls, other_slot_corrupted=f"{other_corrupt}/{other_n}",
                      readable=sm["readable"], P_valid=sm["P_valid"], E_complete=sm["E_complete"], success=sm["success"],
                      level_agreement_L3_vs_L2fit=ev["agree_l2"])
        # G5 field agreement (final L2 fit vs final L3) over c-present slots
        ag = []
        for j, (b, *_r) in enumerate(sel):
            for s2 in range(2):
                if ci["pres"][b, s2]:
                    ag += list(tracker.field_agreement(ev["zf"][j][s2], ev["l2c"][j].get(s2)).values())
        G5.setdefault(m, []).extend(ag)
    sa_i = {m: succ(ev) for m, ev in evs.items()}
    rec["paired_success_ci"] = {"revise - cascade": boot(sa_i["revise"], sa_i["cascade"]),
                                "revise - blind": boot(sa_i["revise"], sa_i["blind"])}
    INJ[kind] = rec
R["paired_injected"] = INJ
R["G5_field_agreement_after_injected"] = {m: float(np.mean(v)) for m, v in G5.items()}
print("injected done", time.time() - T0); sys.stdout.flush()

# ------------------------------------------------------------------ reverse injection (L2 corrupted, concept correct)
balls = [(b, s) for b in base for s in range(2) if ci["pres"][b, s] and ci["ball"][b, s] and s in l2D[b]]
bounce_ok = [(b, s) for b, s in balls if l2D[b][s]["e"] * np.sqrt(2 * C.G * l2D[b][s]["h0"]) >= C.V_REST
             and l2D[b][s]["timp"] < C.T - 2]
selT = [balls[i] for i in rngI.choice(len(balls), size=min(C.N_INJECT // 2, len(balls)), replace=False)]
selB = [bounce_ok[i] for i in rngI.choice(len(bounce_ok), size=min(C.N_INJECT // 2, len(bounce_ok)), replace=False)]
REV = {}
for tag, sel in (("teleport", selT), ("bounce_removed", selB)):
    idx = np.array([b for b, _ in sel], dtype=np.int64)
    if len(sel) == 0:
        REV[tag] = dict(n=0, note="no eligible states")
        continue
    x2 = D.x[1][torch.from_numpy(idx).to(dev)].clone()
    for j, (b, s) in enumerate(sel):
        if tag == "teleport":
            fr = x2[j, s, 6:9]
            sh = torch.full_like(fr, -1.0); sh[:, :-3] = fr[:, 3:]
            x2[j, s, 6:9] = sh
        else:
            t0 = int(np.ceil(l2D[b][s]["timp"]))
            x2[j, s, t0:] = x2[j, s, -1:].expand(C.T - t0, -1, -1)
    evs, _ = run_injected([(b, s, None, None) for b, s in sel], zD[idx].copy(), x2, tag)
    f0 = tracker.concept_fields(zD[idx])
    rec = {}
    for m, ev in evs.items():
        cls = dict(unchanged=0, valid_alternative=0, corrupted=0)
        for j, (b, s) in enumerate(sel):
            if not ev["kc"]["correct"][j, s]:
                cls["corrupted"] += 1
            elif same_concept(ev["zf"][j][s], f0[j][s]):
                cls["unchanged"] += 1
            else:
                cls["valid_alternative"] += 1
        sm = summarize(ev)
        rec[m] = dict(n=len(sel), **cls, readable=sm["readable"], P_valid=sm["P_valid"], E_complete=sm["E_complete"],
                      success=sm["success"])
    REV[tag] = rec
R["reverse_injection"] = REV
print("reverse done", time.time() - T0); sys.stdout.flush()

# ------------------------------------------------------------------ gates
log = [json.loads(l) for l in (OUT / "train_log.jsonl").read_text().splitlines()]
v0, vl = log[0]["val"], log[-1]["val"]
G = {}
G["G1"] = dict(val_step0=v0, val_final=vl, ratio=[b / a for a, b in zip(v0, vl)],
               passed=all(b <= 0.5 * a for a, b in zip(v0, vl)))
oc = R["ordinary"]["cascade"]
G["G2"] = dict(readable=oc["readable"], n=oc["n"], passed=oc["readable"] >= 0.8 * oc["n"])
G["G3"] = dict(success=oc["success"], n=oc["n"], passed=oc["success"] <= 0.9 * oc["n"])
# G4 diagnostic on generator validation scenes
with torch.no_grad():
    vs = world.sample_scenes(512, np.random.default_rng(C.VAL_SEED + 7))
    cv, z0, L2v, _ = world.batch_tensors(vs, dev)
    gg = torch.Generator(device=dev).manual_seed(77)
    e3 = torch.randn(z0.shape, generator=gg, device=dev); e2 = torch.randn(L2v.shape, generator=gg, device=dev)
    e1 = torch.randn((512, 3, C.T, 32, 32), generator=gg, device=dev)
    x3 = 0.5 * z0 + 0.5 * e3
    one = lambda v: torch.full((512,), v, device=dev)

    def l3err(x2, s2, blind):
        errs = []
        for i in range(0, 512, 128):
            sl = slice(i, i + 128)
            with torch.autocast("cuda", dtype=torch.float16):
                v3 = net(cv[sl], x3[sl], x2[sl], e1[sl], one(0.5)[sl], one(s2)[sl], one(1.0)[sl],
                         torch.full((128,), blind, device=dev, dtype=torch.bool))[0].float()
            errs.append(((x3[sl] - 0.5 * v3 - z0[sl]) ** 2).mean().item())
        return float(np.mean(errs))
    full = l3err(L2v, 0.0, False); blind = l3err(L2v, 0.0, True); noisy = l3err(e2, 1.0, False)
G["G4"] = dict(mse_full=full, mse_blind=blind, mse_full_L2_pure_noise=noisy,
               passed=(full <= 0.5 * blind) and abs(blind - noisy) <= 0.1 * noisy)
g5 = R["G5_field_agreement_after_injected"]
G["G5"] = dict(revise=g5.get("revise"), blind=g5.get("blind"), passed=g5.get("revise", 0) >= 0.8)
# G6 origin of cascade failures
orig = dict(concept_incorrect_at_D=0, concept_ok_but_L2_inconsistent_or_unphysical=0, L1_or_rendering=0)
for b, r in enumerate(EVS["cascade"]["res"]):
    if r["success"]:
        continue
    if not kD["correct"][b].all():
        orig["concept_incorrect_at_D"] += 1
        continue
    bad = not agreeD[b].all()
    for s in range(2):
        f = l2D[b].get(s)
        if ci["pres"][b, s] and f and (f["rms"] > C.FIT_RMS or abs(f["g"] - C.G) > C.G_TOL * C.G):
            bad = True
    orig["concept_ok_but_L2_inconsistent_or_unphysical" if bad else "L1_or_rendering"] += 1
G["G6"] = orig
R["gates"] = G
R["gpu_seconds"] = time.time() - T0
R["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
(EV / "p3_results.json" if DRY else OUT / "p3_results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

# contact sheet: first 8 test clips, every other frame, per schedule
try:
    from PIL import Image
    rows = []
    names = ["cascade", "revise", "blind", "joint", "oracle_L3 (diagnostic)"]
    for b in range(8):
        for k in names:
            v = EVS[k]["video_u8"][b]
            rows.append(np.concatenate([np.pad(v[t], ((1, 1), (1, 1), (0, 0)), constant_values=255) for t in range(0, C.T, 2)], 1))
        rows.append(np.full((6, rows[-1].shape[1], 3), 255, np.uint8))
    img = np.concatenate(rows, 0)
    Image.fromarray(img).resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST).save(EV / "sheet_first8.png")
except Exception as ex:
    print("sheet skipped", ex)
print(json.dumps({k: R[k] for k in ("calls", "gates", "gpu_seconds", "peak_gib")}, indent=1, default=str))
