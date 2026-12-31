"""Trajectory probes of the posterior concepts (audit Part 1.5, 2026-12-31; EXPLORATORY; CPU only; post hoc).

Why: question D's "future-specific" targets were motion = (final - frame-4 position) / 10 and final position. With the
frame-4 position among the context features, motion is a linear function of final position and the context, so D had
effectively ONE target. D's context baseline was also LINEAR in the simulator state, while the future depends on the
context non-linearly (wall clamps), so a gain of context + z over context could reflect z linearizing context
information rather than carrying future-specific information.

Here, on dev2 contexts 0..2047, with targets from the true trajectory (positions at frames 4..14):
  mid_positions      positions of both digits at frames 7 and 10                               (8 dims)
  contact_time       first change of a digit's per-frame displacement (index 0..9; 10 = none);
                     the displacement before the first step is the context velocity (state4)    (2)
  any_contact        contact_time < 10                                                           (2)
  n_direction_changes number of displacement changes over the 10 future steps                  (2)
  vel_before_contact displacement just before the first change (inferable from the context)     (4)
  vel_after_contact  displacement one step after the first change (redrawn at the wall;
                     = vel_before if no contact)                                                 (4)
  final_position, motion (D's targets, for comparison)                                           (4 + 4)
Context baselines: (lin) D's linear simulator context (state at frame 4 + frame-4 positions); (lin+bayes) the same plus
E[target | c], the mean of the target over the 64 valid reference futures of the context (ev.refs): a Monte-Carlo
estimate of the Bayes-optimal context-only predictor, so a gain over it is information about THIS future.
Features: deterministic one-hot (z1, z2) and soft (q1, q2 | deterministic z1), from hrc_audit_lik.py.
Positive controls: (PC-tokens) the true future's 340 code tokens (kernel = number of equal tokens at equal positions);
(PC-noisy) the target plus Gaussian noise of equal variance (expected gain known to be large).
Statistics: hrc_probe_v2.gain_over_context (ridge, 2-fold by context parity, bootstrap CI, 1,000 permutations of the
feature rows across contexts with refit). -> results/hrc/audit12/traj_probe_<arm>.json

Permutation count (2026-12-31 amendment, user-approved; EXPLORATORY): the first launch used 1,000 permutations per run
and took ~2.8 h per run under CPU contention. It was stopped after seed 40's first run (lin/deterministic/onehot_both).
The remaining runs use --nperm 200 (p-value resolution 1/201 ~= 0.005; at 1,000 it is 1/1001 ~= 0.001). That run's
1,000-permutation p-values are carried over verbatim from its log (--carry), rounded to 3 decimals there; its gain,
context-only and context+z R^2 and bootstrap CI are deterministic and are recomputed (no permutations); its null_mean
and null_95 were never written and are not recoverable. Every result records its own n_perm and p_resolution. The
JSON is now written after every run. No preregistered threshold or verdict depends on these probes."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import hrc_common as H  # noqa: E402
import hrc_probe_v2 as P  # noqa: E402

N = 2048


def traj_targets(tr, v0):
    """tr (..., 11, 2, 2) positions at frames 4..14; v0 (..., 2, 2) context velocity (dx, dy) -> dict of (..., d)."""
    vel = np.diff(tr, axis=-3)                                            # (..., 10, 2, 2)
    prev = np.concatenate([v0[..., None, :, :], vel[..., :-1, :, :]], -3)
    ch = (vel != prev).any(-1)                                            # (..., 10, 2): change at step t
    t_first = np.where(ch.any(-2), ch.argmax(-2), 10)                     # (..., 2)
    sh = tr.shape[:-3]
    idx_b = np.clip(t_first - 1, -1, 9)
    vb = np.where((idx_b >= 0)[..., None], np.take_along_axis(vel, np.clip(idx_b, 0, 9)[..., None, :, None].repeat(2, -1), -3)[..., 0, :, :], v0)
    idx_a = np.clip(t_first + 1, 0, 9)
    va = np.take_along_axis(vel, idx_a[..., None, :, None].repeat(2, -1), -3)[..., 0, :, :]
    va = np.where((t_first < 10)[..., None], va, vb)
    f = lambda x: x.reshape(*sh, -1).astype(np.float64)
    return dict(mid_positions=f(tr[..., [3, 6], :, :]), contact_time=f(t_first), any_contact=f(t_first < 10),
                n_direction_changes=f(ch.sum(-2)), vel_before_contact=f(vb), vel_after_contact=f(va),
                final_position=f(tr[..., -1, :, :]), motion=f((tr[..., -1, :, :] - tr[..., 0, :, :]) / 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nperm", type=int, default=1000)
    ap.add_argument("--carry", default="", help="log with finished 1,000-permutation runs to carry over (see docstring)")
    a = ap.parse_args()
    P.NPERM = a.nperm
    carried = {}
    if a.carry:
        import ast
        for line in open(a.carry, encoding="utf-8"):
            parts = line.split(" ", 2)
            if len(parts) == 3 and parts[2].startswith("{"):
                carried[f"{parts[0]}/{parts[1]}"] = ast.literal_eval(parts[2][:parts[2].rindex("}") + 1])
    torch.set_num_threads(4)
    t0 = time.time()
    ev = H.C.dev2()
    L = np.load(os.path.join(H.RUNS, "audit12", f"{a.arm}_lik.npz"))
    post = torch.load(os.path.join(H.RUNS, "eval", a.arm, "post.pt"), weights_only=False)
    g = np.arange(N)
    pos = ev.pos[:N].numpy().astype(np.float64)
    st4 = np.asarray(ev.state4[:N], np.float64)                            # (N, 2, 4) sx, sy, dx, dy
    v0 = st4[..., 2:4]
    T = traj_targets(pos, v0)
    refs = ev.refs[:N].numpy().astype(np.float64)                          # (N, 64, 11, 2, 2)
    TR = traj_targets(refs, np.repeat(v0[:, None], refs.shape[1], 1))
    bayes = np.concatenate([TR[k].mean(1) for k in T], 1)                  # E[target | c] for every target
    lin = np.concatenate([st4.reshape(N, -1), pos[:, 0].reshape(N, -1)], 1)
    zs = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-9)
    K_lin = P.kern(lin)                                                    # D's (unstandardized) linear context
    K_lb = P.kern(np.concatenate([zs(lin), zs(bayes)], 1))
    targets = {k: (v, None) for k, v in T.items()}
    z1, z2, q2 = L["det_z1"], L["det_z2"], L["det_q2"].astype(np.float32).reshape(N, -1)
    q1 = post["q1"].float().numpy().reshape(N, -1)
    feats = {"deterministic/onehot_both": P.kern(P.onehot(np.concatenate([z1, z2], 1))),
             "deterministic/soft_both": P.kern(np.concatenate([q1, q2], 1))}
    tok = H.C.load_tok("A_ovr", dev="cpu")
    with torch.no_grad():
        codes, _ = H.C.encode(tok, ev.frames[:N], bs=64, dev="cpu")
    cn = codes.numpy()
    Kt = np.zeros((N, N))
    for i in range(0, N, 128):
        Kt[i:i + 128] = (cn[i:i + 128, None, :] == cn[None, :, :]).sum(-1)
    rng = np.random.default_rng(a.seed)
    noisy = np.concatenate([zs(v) + rng.standard_normal(v.shape) for v in T.values()], 1)
    res = dict(label="EXPLORATORY post-hoc trajectory probes (audit Part 1.5; PROTOCOL_HRC.md §12.11)", arm=a.arm, n=N,
               targets_dims={k: int(v.shape[1]) for k, v in T.items()},
               target_stats={k: dict(mean=v.mean(0).round(3).tolist()) for k, v in T.items()},
               share_with_future_contact=float((T["contact_time"] < 10).mean()), results={})
    runs = [("lin", K_lin, nm, Kz) for nm, Kz in feats.items()] + [("lin+bayes", K_lb, nm, Kz) for nm, Kz in feats.items()] + \
           [("lin+bayes", K_lb, "PC_true_future_tokens", Kt), ("lin+bayes", K_lb, "PC_noisy_target", P.kern(noisy))]
    res["label"] += "; EXPLORATORY, not confirmatory; permutation counts per run in n_perm"
    res["nperm_default"] = a.nperm
    out = os.path.join(H.RES, "audit12", f"traj_probe_{a.arm}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for cname, Kc, fname, Kz in runs:
        key = f"{cname}/{fname}"
        if key in carried:
            P.NPERM = 0                                                    # deterministic parts only
            r = det_only(Kc, Kz, targets, g, a.seed)
            P.NPERM = a.nperm
            for k, v in r.items():
                v.update(p_perm=float(carried[key][k][1]), n_perm=1000, p_resolution=1 / 1001, null_mean=None, null_95=None,
                         p_source="carried over from the stopped 1,000-permutation run's log (rounded to 3 dp)",
                         gain_logged=float(carried[key][k][0]))
        else:
            r = P.gain_over_context(Kc, Kz, targets, g, a.seed, "r2")
            for v in r.values():
                v.update(n_perm=a.nperm, p_resolution=1 / (a.nperm + 1))
        res["results"][key] = r
        print(cname, fname, {k: (round(v["gain"], 3), round(v["p_perm"], 3)) for k, v in r.items()}, round(time.time() - t0), "s", flush=True)
        res["seconds"] = round(time.time() - t0)
        json.dump(res, open(out, "w", newline="\n"), indent=1)
    assert not torch.cuda.is_initialized()
    res["complete"] = True
    json.dump(res, open(out, "w", newline="\n"), indent=1)
    print("wrote", flush=True)


def det_only(Kc, Kz, targets, g, seed):
    """gain_over_context's deterministic parts (R^2 of context and context + z, bootstrap CI); no permutations."""
    R0, R1 = P.Ridge(Kc, g), P.Ridge(Kc + Kz, g)
    out = {}
    for nm, (Y, _) in targets.items():
        P0, P1 = R0.predict(Y), R1.predict(Y)
        se0, sst = P.r2_parts(Y, P0, g); se1, _ = P.r2_parts(Y, P1, g)
        b, o = P.r2_from(se0, sst, g), P.r2_from(se1, sst, g)
        out[nm] = dict(context_only=float(b), context_plus_z=float(o), gain=float(o - b), ci95=P.boot_r2_gain(se0, se1, sst, g, seed))
    return out


if __name__ == "__main__":
    main()
