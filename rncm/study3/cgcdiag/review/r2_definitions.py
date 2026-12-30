"""Review item 2: precise-but-illegal plans. Per realization of every part-G plan (saved detections; CPU only):
precise (evaluator rule), legal (evaluator rule), the legality bottleneck (worst windowed px), the RMSE to the nearest
reference, the per-frame error profile against that reference (max px, frame of the max, frames above 4.361 px), and
the minimum inter-object distance of the tracked trajectory (occlusion / crossing proxy).
usage: python r2_definitions.py ARM
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rcommon as R  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

KP, R_G = 16, 3


def main(arm):
    t0 = time.time()
    ev = R.C.dev2()
    g = torch.load(os.path.join(R.RUNS, arm, "gate.pt"), weights_only=False)
    nc = g["nc"]
    det = g["det"].view(nc, KP, R_G, 10, 2, 2).reshape(nc, KP * R_G, 10, 2, 2).float()
    k = KP * R_G
    out = {x: np.zeros((nc, k)) for x in ("precise", "legal", "worst", "rmse", "maxerr", "argmax_frame", "n_over", "min_sep", "rmse_ref_illegal")}
    for a in range(0, nc, 8):
        ii = np.arange(a, min(nc, a + 8))
        d = det[ii]
        m = len(ii)
        raw = R.EM.with_frame4(d, ev, ii)
        graphs = [ev.graphs[i] for i in ii]
        gk = [gg for gg in graphs for _ in range(k)]
        start = ev.pos[ii, 0][:, None].expand(-1, k, -1, -1).reshape(-1, 2, 2)
        tpos = R.M.track_legal(raw.reshape(m * k, 11, 2, 2), start, gk).view(m, k, 11, 2, 2)
        ill, worst = R.M.illegal_videos(raw.numpy(), graphs, R.EM.TOL_ILL, unordered=True, w=2)
        refs = ev.refs[ii].numpy().astype(np.float64)
        tp = tpos.numpy().astype(np.float64)
        dist = np.sqrt(((tp[:, :, None] - refs[:, None]) ** 2).sum(-1).mean((-1, -2)))          # (m, k, M)
        j = dist.argmin(2)
        best = refs[np.arange(m)[:, None], j]                                                     # (m, k, 11, 2, 2)
        fe = np.sqrt(((tp - best) ** 2).sum(-1)).max(-1)                                          # (m, k, 11) per-frame max over objects
        out["precise"][ii] = dist.min(2) <= R.EM.EPS_COV
        out["legal"][ii] = ~np.asarray(ill, bool)
        out["worst"][ii] = worst
        out["rmse"][ii] = dist.min(2)
        out["maxerr"][ii] = fe[..., 1:].max(-1)
        out["argmax_frame"][ii] = fe[..., 1:].argmax(-1) + 5
        out["n_over"][ii] = (fe[..., 1:] > R.EM.TOL_ILL).sum(-1)
        out["min_sep"][ii] = np.sqrt(((tp[..., 1:, 0, :] - tp[..., 1:, 1, :]) ** 2).sum(-1)).min(-1)
    # are the references themselves legal under the legality metric? (sanity: they are simulator trajectories)
    rr = ev.refs[:32, :16].numpy()                                                                # (32, 16, 11, 2, 2)
    ill_ref, _ = R.M.illegal_videos(rr, [ev.graphs[i] for i in range(32)], R.EM.TOL_ILL, unordered=True, w=2)
    R.check_no_gpu()
    np.savez_compressed(os.path.join(R.OUT, f"r2_{arm}.npz"), **{x: v.reshape(nc, KP, R_G) for x, v in out.items() if x != "rmse_ref_illegal"},
                        ref_illegal_rate=np.array(float(np.asarray(ill_ref).mean())))
    print(arm, "done", round(time.time() - t0), "s; refs illegal rate", float(np.asarray(ill_ref).mean()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
