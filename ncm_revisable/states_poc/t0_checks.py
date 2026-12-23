"""T0 technical checks + concept identifiability from trajectories (before any training)."""
import time, sys
import numpy as np
import torch
import config3 as K
from config3 import C
import world, tracker
import states as ST, model_states as MS, sampler2 as S2
from common import setup_gpu, ledger, dump, TAU

dev = setup_gpu()
t0 = time.time()
R = {}

# 1. encode / decode round trip
sc = world.sample_scenes(1000, np.random.default_rng(11))
g = ST.gt_states(sc)
z = ST.encode_states(g)
d = ST.decode_states(z)
p = g["pres"]
R["T0_1_roundtrip"] = dict(pres=bool((d["pres"] == p).all()), cat=bool((d["cat"][p] == g["cat"][p]).all()),
                           col=bool((d["col"][p] == g["col"][p]).all()),
                           x_err=float(np.abs(d["x"] - g["x"])[p].max()), h_err=float(np.abs(d["h"] - g["h"])[p].max()),
                           state_readable=float(d["state_readable"].mean()))
R["T0_1_pass"] = (R["T0_1_roundtrip"]["pres"] and R["T0_1_roundtrip"]["cat"] and R["T0_1_roundtrip"]["col"]
                  and R["T0_1_roundtrip"]["x_err"] < 1e-5 and R["T0_1_roundtrip"]["h_err"] < 1e-5
                  and R["T0_1_roundtrip"]["state_readable"] == 1.0)

# 2. rendering of GT states: identical to the pilot data path
L1, _ = world.render_scenes(sc, dev)
v_gt, _ = world.render(g["pres"], g["cat"], g["col"], g["x"], g["h"], dev)
v_dec = ST.render_states(d, dev)
R["T0_2"] = dict(gt_arrays_vs_pilot_path_bit_identical=bool(torch.equal(v_gt * 2 - 1, L1)),
                 decoded_vs_gt_max_abs=float((v_dec - v_gt).abs().max()))
R["T0_2_pass"] = R["T0_2"]["gt_arrays_vs_pilot_path_bit_identical"] and R["T0_2"]["decoded_vs_gt_max_abs"] < 1e-4

# 3. tracker clean check on GT-state renders; direct-state verdict agreement
cond = world.encode_cond(sc)
rr = ST.judge_render(z, cond, TAU, dev)
rd = ST.judge_direct(z, cond, TAU, dev)
R["T0_3"] = dict(render_success=sum(r["success"] for r in rr), direct_success=sum(r["success"] for r in rd), n=1000,
                 PE_agreement=float(np.mean([(a["P"] == b["P"] or not a["R"]) and a["E"] == b["E"] for a, b in zip(rr, rd)])))
R["T0_3_pass"] = R["T0_3"]["render_success"] == 1000 and R["T0_3"]["direct_success"] == 1000

# 4. exact-velocity sampler test (no training)
n = 8
x0_3 = torch.randn(n, 2, C.D3, device=dev); x0_2 = torch.randn(n, 2, C.T, K.D_STATE, device=dev)


def exact(cond_, x3, x2, s3, s2, blind):
    v3 = (x3 - x0_3) / s3 if s3 > 0 else torch.zeros_like(x3)
    v2 = (x2 - x0_2) / s2 if s2 > 0 else torch.zeros_like(x2)
    return v3, v2


noise = S2.make_noise(n, 3, dev)
cnd = torch.zeros(n, 2, C.DC, device=dev)
errs = {}
for f in K.FACTORS:
    lg = []
    D = S2.prefix(exact, cnd, noise, f, lg)
    outs = dict(prefix_D=D, frozen=S2.frozen_cascade(exact, cnd, noise, f, []), joint=S2.joint(exact, cnd, noise, f, []),
                revise=S2.revise_from(exact, cnd, D, noise, f, []), blind=S2.revise_from(exact, cnd, D, noise, f, [], blind=True),
                layout_only=S2.layout_only_from(exact, cnd, D, noise, f, []), joint_from_D=S2.joint_from(exact, cnd, D, noise, f, []))
    for k, st in outs.items():
        errs[f"N{16 * f}_{k}"] = max(float((st.x[0] - x0_3).abs().max()), float((st.x[1] - x0_2).abs().max()))
    st = S2.traj_from_concept(exact, cnd, x0_3, noise, f, [])
    errs[f"N{16 * f}_traj_from_concept"] = float((st.x[1] - x0_2).abs().max())
    st = S2.concept_from_traj(exact, cnd, x0_2, noise, f, [])
    errs[f"N{16 * f}_concept_from_traj"] = float((st.x[0] - x0_3).abs().max())
R["T0_4_exact_velocity_max_err"] = errs
R["T0_4_pass"] = max(errs.values()) < 1e-5

# 5. no-correction test: non-physical states are rendered and tracked back exactly
sc5 = world.sample_scenes(300, np.random.default_rng(12))
g5 = ST.gt_states(sc5)
rng = np.random.default_rng(13)
for b in range(300):
    s = int(np.nonzero(sc5["present"][b])[0][0])
    kind = b % 5
    if kind == 0: g5["h"][b, s, 6:9] += 3                       # teleport
    if kind == 1: g5["pres"][b, s, 7:9] = False                 # flicker
    if kind == 2: g5["h"][b, s, 12:] = -2                       # penetration
    if kind == 3: g5["h"][b, s, 4:8] = g5["h"][b, s, 4]         # hover
    if kind == 4: g5["cat"][b, s, 8:] = 1 - g5["cat"][b, s, 8:] # identity flip
z5 = ST.encode_states(g5)
v5 = ST.render_states(ST.decode_states(z5), dev)
trk = tracker.track_video(v5)
herr, perr, cerr = 0.0, 0, 0
for b in range(300):
    for s in range(2):
        if not sc5["present"][b, s]:
            continue
        k = int(sc5["col"][b, s])
        pr = g5["pres"][b, s]
        perr += int((trk["present"][b][:, k] != pr).sum())
        herr = max(herr, float(np.abs(trk["h"][b][pr, k] - g5["h"][b, s][pr]).max()))
        cerr += int((trk["cat"][b][pr, k] != g5["cat"][b, s][pr]).sum())
R["T0_5_no_correction"] = dict(max_h_err_px=herr, presence_errors=perr, category_errors=cerr)
R["T0_5_pass"] = herr <= 0.07 and perr == 0 and cerr == 0

# 6. blind isolation, bit-identical
torch.manual_seed(0)
for devname in ("cpu", "cuda"):
    net = MS.Net().to(devname)
    with torch.no_grad():
        for prm in net.parameters():
            prm.add_(torch.randn_like(prm) * 0.05)
    B = 4
    c6 = torch.from_numpy(cond[:B]).to(devname); x3 = torch.randn(B, 2, C.D3, device=devname)
    a2 = torch.randn(B, 2, C.T, K.D_STATE, device=devname); b2 = torch.randn(B, 2, C.T, K.D_STATE, device=devname)
    s3 = torch.full((B,), 0.5, device=devname)
    bl = torch.ones(B, dtype=torch.bool, device=devname); fu = torch.zeros(B, dtype=torch.bool, device=devname)
    with torch.no_grad():
        oa = net(c6, x3, a2, s3, torch.zeros(B, device=devname), bl)[0]
        ob = net(c6, x3, b2, s3, torch.full((B,), 0.7, device=devname), bl)[0]
        fa = net(c6, x3, a2, s3, torch.zeros(B, device=devname), fu)[0]
        fb = net(c6, x3, b2, s3, torch.full((B,), 0.7, device=devname), fu)[0]
    R[f"T0_6_{devname}"] = dict(blind_bit_identical=bool(torch.equal(oa, ob)), full_changes=float((fa - fb).abs().max()))
R["T0_6_pass"] = all(R[f"T0_6_{x}"]["blind_bit_identical"] and R[f"T0_6_{x}"]["full_changes"] > 1e-4 for x in ("cpu", "cuda"))
R["n_params"] = MS.n_params(MS.Net())

# 7. identifiability of concept fields from the trajectory (V2 targets)
sc7 = world.sample_scenes(2000, np.random.default_rng(14))
z7 = ST.encode_states(ST.gt_states(sc7))
fitc = ST.concepts_from_traj(z7, dev)
gtc = ST.gt_concepts(sc7)
strict = {f: [] for f in ("x", "h0", "tr", "e", "timp", "trest")}
match, eq_only = [], 0
for b in range(2000):
    for s in range(2):
        a, f_ = gtc[b][s], fitc[b][s]
        if not a["pres"]:
            match.append(not f_["pres"]); continue
        m = ST.concept_match(a, f_); match.append(m)
        tol = dict(x=abs(a["x"] - f_["x"]) <= C.TOL["x"], h0=abs(a["h0"] - f_["h0"]) <= C.TOL["h0"],
                   tr=abs(a["tr"] - f_["tr"]) <= C.TOL["tr"], e=tracker.e_agree(a["e"], a["h0"], f_["e"], f_["h0"]),
                   timp=abs(a["timp"] - f_["timp"]) <= C.TOL["timp"], trest=abs(a["trest"] - f_["trest"]) <= C.TOL["trest"])
        for k_, v_ in tol.items():
            strict[k_].append(v_)
        if m and not all(tol.values()):
            eq_only += 1
R["T0_7_identifiability"] = dict(slots=len(match), concept_match_rate=float(np.mean(match)),
                                 matched_only_by_observational_equivalence=eq_only,
                                 strict_field_rate={k_: float(np.mean(v_)) for k_, v_ in strict.items()})
R["T0_7_pass"] = R["T0_7_identifiability"]["concept_match_rate"] >= 0.995

R["all_pass"] = all(v for k, v in R.items() if k.endswith("_pass"))
sec = time.time() - t0
R["gpu_seconds"] = sec
dump("t0_checks.json", R)
ledger("T0 checks", sec)
for k, v in R.items():
    print(k, v)
