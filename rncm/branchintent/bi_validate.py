"""Validate the branching-intent environment and evaluator on CPU (no GPU, no download).
Writes results/branchintent/validation.json.

1. detection accuracy on rendered simulator frames (clean, blurred, noisy);
2. EPS calibration on a separate calibration set (95th percentile of nearest-reference RMSE of held-out simulator
   futures, detected from rendered frames);
3. dev set (256 contexts, 100 exact references each): the simulator itself and deliberately broken generators, each
   with K = 16 samples per context. Every broken generator must be caught by the metric meant to catch it, and the
   simulator must be legal, ~95% precise, at the coverage ceiling, and calibrated;
4. goal-readout agreement with the simulator's true final intent;
5. generation throughput and storage.
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import bi_sim as B  # noqa: E402
import bi_metrics as BM  # noqa: E402

RNCM = os.path.dirname(HERE)
OUT = os.path.join(RNCM, "results", "branchintent")
os.makedirs(OUT, exist_ok=True)
SEED_CAL, SEED_DEV, SEED_GEN = 81_001, 81_101, 81_201
N_CAL = N_DEV = int(os.environ.get("BI_N", 256))
M_REF, K = 100, 16
NF = B.T - B.T_CTX


def blur(f, sig=0.8):
    r = np.arange(-2, 3)
    k = np.exp(-r ** 2 / (2 * sig ** 2)); k /= k.sum()
    p = np.pad(f, [(0, 0)] * (f.ndim - 2) + [(2, 2), (2, 2)], mode="edge")
    h = sum(k[i] * p[..., :, i:i + f.shape[-1]] for i in range(5))
    return sum(k[i] * h[..., i:i + f.shape[-2], :] for i in range(5))


def sim_futures(ds, rng, rule="tau", hazard=B.H_SWITCH):
    n = len(ds["_eps"])
    P, Gf = np.zeros((n, K, NF, 2)), np.zeros((n, K), int)
    for i, e in enumerate(ds["_eps"]):
        for k in range(K):
            P[i, k], gs, _ = B.future(rng, e["state4"], e["D"], e["free"], rule=rule, hazard=hazard)
            Gf[i, k] = gs[-1]
    return P, Gf


def render_set(ds, P):
    n = P.shape[0]
    F = np.zeros(P.shape[:2] + (NF, B.HW, B.HW), np.float32)
    for i in range(n):
        lms = [tuple(l) for l in ds["lms"][i]]
        for k in range(P.shape[1]):
            F[i, k] = B.render(ds["free"][i], lms, P[i, k])
    return np.round(F * 255) / np.float32(255)


def summarize(o):
    return {k: float(np.mean(v)) for k, v in o.items()}


def main():
    t0 = time.time()
    res = dict(params=dict(TAU=B.TAU, H_SWITCH=B.H_SWITCH, SPEED=B.SPEED, JITTER=B.JITTER, VMAX=BM.VMAX,
                           WALL_CLEAR=BM.WALL_CLEAR, STATIC_TOL=BM.STATIC_TOL, N_DEV=N_DEV, M_REF=M_REF, K=K))
    # ---- calibration set: EPS
    t = time.time()
    cal = B.make_set(SEED_CAL, N_CAL, M_REF)
    res["throughput_episodes_per_s"] = N_CAL / (time.time() - t)          # incl. refs; reported below separately
    P, _ = sim_futures(cal, np.random.default_rng(SEED_CAL + 7))
    Fc = render_set(cal, P[:, :4])
    det, _, _ = BM.detect(Fc)
    d = np.array([BM.rmse(det[i][:, None], cal["refs"][i][None]).min(1) for i in range(N_CAL)])
    eps = float(np.percentile(d, 95))
    res["eps"] = eps
    res["detect_err_px_clean"] = dict(mean=float(np.linalg.norm(det - P[:, :4], axis=-1).mean()),
                                      max=float(np.linalg.norm(det - P[:, :4], axis=-1).max()))
    for name, f in (("blur", blur(Fc)), ("noise", np.clip(Fc + np.random.default_rng(1).normal(0, 0.03, Fc.shape), 0, 1))):
        dd, _, _ = BM.detect(f)
        e = np.linalg.norm(dd - P[:, :4], axis=-1)
        res[f"detect_err_px_{name}"] = dict(mean=float(e.mean()), max=float(e.max()))
    print("eps", round(eps, 3), "detect", res["detect_err_px_clean"], flush=True)

    # ---- dev set and generators
    dev = B.make_set(SEED_DEV, N_DEV, M_REF)
    ref_goals = [[BM.goal_readout(dev["pos"][i, B.T_CTX - 1], t, dev["D"][i], dev["free"][i]) for t in dev["refs"][i]]
                 for i in range(N_DEV)]
    rng = np.random.default_rng(SEED_GEN)
    P_sim, G_sim = sim_futures(dev, rng)
    gens = {}
    SIMF = render_set(dev, P_sim)
    gens["SIM"] = lambda: SIMF
    # readout agreement with the true final intent (on simulator samples)
    rd = np.array([[BM.goal_readout(dev["pos"][i, B.T_CTX - 1], P_sim[i, k], dev["D"][i], dev["free"][i]) for k in range(K)]
                   for i in range(N_DEV)])
    res["goal_readout_agreement"] = float((rd == G_sim).mean())
    res["goal_readout_unreadable"] = float((rd < 0).mean())
    p4 = dev["pos"][:, B.T_CTX - 1]
    gens["STATIC"] = lambda: render_set(dev, np.repeat(np.repeat(p4[:, None, None], NF, 2), K, 1))
    v = p4 - dev["pos"][:, B.T_CTX - 2]
    lin = np.clip(p4[:, None] + v[:, None] * np.arange(1, NF + 1)[None, :, None], 0, B.HW - 1)
    gens["LINEAR"] = lambda: render_set(dev, np.repeat(lin[:, None], K, 1))
    gens["MODE_GOAL"] = lambda: render_set(dev, sim_futures(dev, rng, rule="mode", hazard=0.0)[0])
    gens["UNIFORM_GOAL"] = lambda: render_set(dev, sim_futures(dev, rng, rule="uniform")[0])
    # straight line towards the simulator-drawn goal, ignoring walls, at the episode's speed
    SL = np.zeros_like(P_sim)
    for i, e in enumerate(dev["_eps"]):
        for k in range(K):
            tgt = B.centre(tuple(dev["lms"][i][G_sim[i, k]]))
            dv = tgt - p4[i]
            L = np.linalg.norm(dv)
            stp = np.minimum(np.arange(1, NF + 1) * e["state4"].s, L)
            SL[i, k] = p4[i] + dv / max(L, 1e-9) * stp[:, None]
    gens["STRAIGHT_LINE"] = lambda: render_set(dev, SL)
    TP = P_sim.copy()
    fc = [np.argwhere(dev["free"][i]) for i in range(N_DEV)]
    for i in range(N_DEV):
        for k in range(K):
            TP[i, k, 5] = B.centre(tuple(fc[i][rng.integers(len(fc[i]))]))
    gens["TELEPORT"] = lambda: render_set(dev, TP)
    qs = [B.centre(tuple(fc[i][rng.integers(len(fc[i]))])) for i in range(N_DEV)]

    def double():
        DB = SIMF.copy()
        for i in range(N_DEV):
            DB[i] = np.maximum(DB[i], B.render(np.ones((B.G, B.G), bool), [], np.repeat(qs[i][None], NF, 0))[None])
        return DB

    def erased():                                   # one obstacle cell erased per video
        ER = SIMF.copy()
        for i in range(N_DEV):
            obs = np.argwhere(~dev["free"][i])
            r, c = obs[i % len(obs)]
            ER[i, :, :, r * B.CELL:(r + 1) * B.CELL, c * B.CELL:(c + 1) * B.CELL] = 0
        return ER
    gens["DOUBLE_AGENT"] = double
    gens["ERASED_ONE_WALL"] = erased
    gens["SIM_BLUR"] = lambda: blur(SIMF).astype(np.float32)
    gens["SIM_NOISE"] = lambda: np.clip(SIMF + np.random.default_rng(SEED_GEN + 5).normal(0, 0.03, SIMF.shape).astype(np.float32), 0, 1)
    res["generators"] = {}
    for name, mk in gens.items():
        t = time.time()
        F = mk()
        o = BM.evaluate(F, dev, eps, ref_goals)
        del F
        res["generators"][name] = summarize(o)
        print(name, {k: round(v, 3) for k, v in res["generators"][name].items()}, round(time.time() - t, 1), "s", flush=True)
    # simulator-vs-references goal-TV at K = 16 is the sampling-noise floor of goal_tv
    res["goal_tv_floor"] = res["generators"]["SIM"]["goal_tv"]
    # throughput of training-data generation (episodes without references) and storage
    t = time.time()
    B.make_set(SEED_DEV + 99, 200)
    eps_s = 200 / (time.time() - t)
    res["train_gen_episodes_per_s_1core"] = eps_s
    res["storage_GB_per_100k_episodes_uint8"] = 100_000 * B.T * B.HW * B.HW / 1e9
    # expectations (written before running; the validation passes only if all hold)
    S, g = res["generators"]["SIM"], res["generators"]
    checks = dict(
        sim_legal=S["ill"] <= 0.01,
        sim_precision_near_095=abs(S["prec"] - 0.95) <= 0.03,
        static_low_precision=g["STATIC"]["prec"] <= S["prec"] - 0.3,
        linear_illegal=g["LINEAR"]["ill"] >= 0.3,
        straight_line_tunnels=g["STRAIGHT_LINE"]["tunnel"] + g["STRAIGHT_LINE"]["wall"] >= 0.2,
        mode_goal_low_coverage=g["MODE_GOAL"]["cov"] <= S["cov"] - 0.1,
        mode_goal_precise=g["MODE_GOAL"]["prec"] >= S["prec"] - 0.05,
        uniform_goal_miscalibrated=g["UNIFORM_GOAL"]["goal_tv"] >= S["goal_tv"] + 0.03,
        teleport_speed=g["TELEPORT"]["speed"] >= 0.5,
        double_exist=g["DOUBLE_AGENT"]["exist"] >= 0.9,
        erased_static=g["ERASED_ONE_WALL"]["static"] >= 0.9,
        blur_robust=g["SIM_BLUR"]["ill"] <= 0.05 and g["SIM_BLUR"]["prec"] >= S["prec"] - 0.05,
        noise_robust=g["SIM_NOISE"]["ill"] <= 0.05 and g["SIM_NOISE"]["prec"] >= S["prec"] - 0.05,
        readout_agreement=res["goal_readout_agreement"] >= 0.8,
    )
    res["checks"] = {k: bool(v) for k, v in checks.items()}
    res["all_checks_pass"] = bool(all(checks.values()))
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(OUT, "validation.json"), "w"), indent=1)
    print("checks", res["checks"], "ALL", res["all_checks_pass"], flush=True)


if __name__ == "__main__":
    main()
