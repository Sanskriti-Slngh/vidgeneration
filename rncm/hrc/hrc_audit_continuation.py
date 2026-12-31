"""CPU audit before the exploratory continuation (PROTOCOL_HRC.md §11.1), CUDA never initialized:
  1. recipe actually used by the HRCv2 runs (config recipe / recipe_spec, RH and tau in every training-log row) vs the
     config's top-level 'shares' field (it recorded the module constant HL.SHARES = v1's shares: metadata only);
  2. GradScaler: optimizer updates skipped on overflow (scheduler steps minus AdamW steps) in every resumable checkpoint
     of the HRC runs (v1 final, v2 midpoint); the learning-rate schedule advanced on those steps (G-FLAT's recipe too);
  3. the step-3,750 checkpoints restore model, optimizer, scheduler, scaler, RNG and data stream: state dicts load into
     fresh objects and round-trip; the scheduler continues the ORIGINAL 7,500-step schedule; the data-stream state equals
     a fresh Source(1000 * seed) advanced by 3,750 batches of 32 (no recomputation beyond the CPU simulator).
-> results/hrc/audit_continuation.json. usage: venv python rncm/hrc/hrc_audit_continuation.py"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import simcoupled as S  # noqa: E402
import hrc_model as HM, hrc_loss as HL  # noqa: E402


def lr_at(s, total=7500):
    warm = max(1, int(0.02 * total))
    return 4e-4 * min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))


def scaler_audit(p):
    c = torch.load(p, map_location="cpu", weights_only=False)
    steps = sorted({float(v["step"]) for v in c["opt"]["state"].values()})
    return c, dict(ckpt=os.path.relpath(p, H.RNCM), step=c["step"], scheduler_steps=c["sched"]["last_epoch"],
                   adamw_updates=steps, skipped_updates=int(c["sched"]["last_epoch"] - steps[-1]),
                   scale=float(c["scaler"]["scale"]), growth_tracker=int(c["scaler"]["_growth_tracker"]),
                   lr_saved=c["sched"]["_last_lr"][0], lr_expected_original_schedule=lr_at(c["sched"]["last_epoch"]))


def main():
    out = dict(recipe={}, gradscaler={}, restore={})
    for s in H.SEEDS:
        gd = os.path.join(H.RUNS, f"gen_HRCv2_s{s}")
        cfg = json.load(open(os.path.join(gd, "config.json")))
        rows = [json.loads(x) for x in open(os.path.join(gd, "log.jsonl"))]
        tr = [r for r in rows if "eval" not in r]
        out["recipe"][f"HRCv2_s{s}"] = dict(
            config_recipe=cfg["recipe"], config_recipe_spec_shares=cfg["recipe_spec"]["shares"], config_top_level_shares=cfg["shares"],
            top_level_shares_equal_v1_constant=cfg["shares"] == HL.SHARES, recipe_spec_equals_v2=cfg["recipe_spec"]["shares"] == HL.SHARES_V2,
            log_rows=len(tr), rows_with_rec_RH=sum("rec_RH" in r for r in tr), rows_with_tau=sum("tau" in r for r in tr),
            tau_first_last_warm=[tr[0].get("tau"), max(r["tau"] for r in tr if r.get("tau") is not None and r["step"] <= 1500)],
            tau_after_1500_all_none=all(r.get("tau") is None for r in tr if r["step"] > 1500),
            verdict="training used recipe v2 (RH rows and the relaxed warm-up are in every log row); only the config's "
                    "top-level 'shares' field was wrong (it recorded HL.SHARES)")
    v1 = json.load(open(os.path.join(H.RUNS, "gen_HRC_s40", "config.json")))
    out["recipe"]["HRC_s40_v1_reference"] = dict(config_top_level_shares=v1["shares"], rows_with_rec_RH=sum(
        "rec_RH" in json.loads(x) for x in open(os.path.join(H.RUNS, "gen_HRC_s40", "log.jsonl"))))
    for nm in ("HRC_s40", "HRC_s41"):
        _, r = scaler_audit(os.path.join(H.RUNS, f"gen_{nm}", "ckpt_last_resumable.pt"))
        out["gradscaler"][nm] = r
    for s in H.SEEDS:
        p = os.path.join(H.RUNS, f"gen_HRCv2_s{s}", "ckpt.pt")
        c, r = scaler_audit(p)
        out["gradscaler"][f"HRCv2_s{s}"] = r
        model = HM.HRCGen()
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: lr_at(t) / 4e-4)
        scaler = torch.amp.GradScaler(enabled=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        sd_round = all(torch.equal(model.state_dict()[k], v) for k, v in c["model"].items())
        src = S.Source(1000 * s)
        for _ in range(c["step"]):
            src.single(32)
        fresh = src.rng.bit_generator.state
        same_stream = json.dumps(fresh, sort_keys=True, default=str) == json.dumps(c["rng"]["src"], sort_keys=True, default=str)
        lr_next = [lr_at(t) for t in range(c["step"], c["step"] + 3)]
        out["restore"][f"HRCv2_s{s}"] = dict(
            step=c["step"], model_state_round_trip=sd_round, optimizer_state_params=len(c["opt"]["state"]),
            scheduler_last_epoch=c["sched"]["last_epoch"], scheduler_lr_after_load=sched.get_last_lr()[0],
            original_schedule_lr_next_steps=lr_next, schedule_total_steps=7500, warmup_steps=150,
            scaler_state=dict(scale=float(c["scaler"]["scale"]), growth_tracker=int(c["scaler"]["_growth_tracker"])),
            rng_streams=sorted(c["rng"]), cuda_rng_states=len(c["rng"]["torch_cuda"]),
            data_stream_state_equals_fresh_stream_after_step=same_stream, compute_units=c["compute"]["units"],
            gen_120k_equals_ckpt_model=all(torch.equal(torch.load(os.path.join(H.RUNS, f"gen_HRCv2_s{s}", "gen_120k.pt"), map_location="cpu")[k], v)
                                          for k, v in c["model"].items()))
        print(s, json.dumps(out["restore"][f"HRCv2_s{s}"], default=str)[:600], flush=True)
    out["gradscaler_note"] = ("every optimizer update skipped on fp16 overflow still advanced the LambdaLR scheduler "
                              "(scaler.step skips, sched.step does not); this is G-FLAT's recipe line for line. The "
                              "schedule is NOT changed for the continuation; the skips are counted and logged.")
    json.dump(out, open(os.path.join(H.RES, "audit_continuation.json"), "w"), indent=1, default=str)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
