"""CPU dry run of the exploratory-continuation evaluation chain (PROTOCOL_HRC.md §11): scoring of the new items (curve2,
passes8, the step-3,750 arms of HRC and of the baselines) and hrc_analyze --prefix HRCv2x end to end, CUDA never
initialized. The standard items are copied from the Phase B dry run's scored outputs (argv[2]: its eval directory);
the new items get SYNTHETIC detections (true positions + noise); the training log is the real HRCv2 log. The numbers
mean nothing; the run checks files, keys, shapes and the analysis. Writes DRYRUN_CONT_OK into results/hrc.
usage: python dryrun_continuation.py <scratch_dir> <phase-B dry-run eval dir>"""
import os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    scratch, prev = sys.argv[1], sys.argv[2]
    real_runs, res_real = H.RUNS, H.RES
    os.makedirs(os.path.join(scratch, "baselines"), exist_ok=True)
    for f in os.listdir(os.path.join(real_runs, "baselines")):
        if f.endswith("_pv.npz"):
            shutil.copy(os.path.join(real_runs, "baselines", f), os.path.join(scratch, "baselines", f))
    H.RUNS = scratch
    H.RES = os.path.join(scratch, "results"); os.makedirs(H.RES, exist_ok=True)
    shutil.copy(os.path.join(res_real, "hrc_analysis_HRCv2_mid.json"), H.RES)
    import hrc_eval as HE, hrc_analyze as HA
    ev = H.C.dev2()
    rng = np.random.default_rng(0)

    def fake(n, sd, rep=1):
        p = ev.pos[:n, 1:].repeat_interleave(rep, 0)
        return (p + torch.as_tensor(rng.normal(0, sd, tuple(p.shape)), dtype=torch.float32)).float()
    fr = lambda n: torch.zeros(n, 10, 64, 64, dtype=torch.uint8)
    score = lambda arm: HE.stage_score(type("A", (), dict(arm=arm))())
    n_small, c_small = 128, 16
    for seed in (40, 41):
        gd = os.path.join(scratch, f"gen_HRCv2_s{seed}"); os.makedirs(gd, exist_ok=True)
        shutil.copy(os.path.join(real_runs, f"gen_HRCv2_s{seed}", "log.jsonl"), gd)
        arm = f"HRCv2x_s{seed}"
        d = H.edir(arm)
        src = os.path.join(prev, "HRC_s40")
        for f in os.listdir(src):
            if f.endswith((".npz", ".pt")) and not f.startswith("curve"):
                shutil.copy(os.path.join(src, f), d)
        for st, sp in ((500, 4.0), (3750, 3.0), (7500, 2.5)):
            HE.save(d, f"curve2_{st:05d}", step=st, n=n_small, n_cov=8, prior_det=fake(n_small, sp), prior_frames_u8=fr(n_small),
                    oracle_det=fake(n_small, 1.5), oracle_frames_u8=fr(n_small), noplan_det=fake(n_small, 4.5), noplan_frames_u8=fr(n_small),
                    cov_det=fake(8, sp, HE.K_COV).view(8, HE.K_COV, 10, 2, 2))
        HE.save(d, "passes8", n=HE.N_VAL, label="DIAGNOSTIC", prior8_det=fake(HE.N_VAL, 2.8), prior8_frames_u8=fr(HE.N_VAL),
                oracle8_det=fake(HE.N_VAL, 1.4), oracle8_frames_u8=fr(HE.N_VAL))
        score(arm)
        # step-3,750 arms on a reduced size (the analysis pairs them only with each other)
        nv0, nc0 = HE.N_VAL, HE.N_COV
        HE.N_VAL, HE.N_COV = n_small, c_small
        for a2, sd in ((f"HRCv2x_s{seed}_at3750", 3.5), (f"GFLAT_s{seed}_at3750", 3.0), (f"GHIER_s{seed}_at3750", 3.0)):
            d2 = H.edir(a2)
            HE.save(d2, "fwd2", det=fake(n_small, sd), frames_u8=fr(n_small), cov_det=fake(c_small, sd, HE.K_COV).view(c_small, HE.K_COV, 10, 2, 2))
            if a2.startswith("HRC"):
                HE.save(d2, "oracle", det=fake(n_small, 2.0), frames_u8=fr(n_small), n=n_small)
            score(a2)
        HE.N_VAL, HE.N_COV = nv0, nc0
    sys.argv = [sys.argv[0], "--prefix", "HRCv2x"]
    HA.main()
    import json
    r = json.load(open(os.path.join(H.RES, "hrc_analysis_HRCv2x.json")))
    assert r["EXPLORATORY"] and r["original_preregistered_midpoint"]["analysis"]["midpoint_stop"] is True
    for s in ("s40", "s41"):
        x = r["per_seed"][s]["exploratory"]
        assert {"A_representation", "B_predictability", "C_realization", "D_architecture", "curves", "at_step_3750"} <= set(x)
        assert [c["step"] for c in x["curves"]] == [500, 3750, 7500] and "NOPLAN" in x["curves"][0] and "PRIOR_COV_over_ceiling" in x["curves"][0]
        assert x["C_realization"]["passes_diagnostic"] is not None and len(x["at_step_3750"]["diffs"]) == 4
    H.RES = res_real
    assert not torch.cuda.is_initialized()
    open(os.path.join(H.RES, "DRYRUN_CONT_OK"), "w").write("continuation dry run passed")
    print("CONTINUATION DRY RUN OK", flush=True)


if __name__ == "__main__":
    main()
