"""R-NCM evaluation pools (review criticism 6: the final pool must stay sealed).

The first roadmap named seed 4321 as the "final test" pool. That is ncm_mac's `test` split (diversity.SEEDS), on which
earlier FVD and probe numbers were already measured, so it is not sealed. All R-NCM pools below are fresh seeds that
appear nowhere else in the repository (checked 2026-12-23 by grep).

  metric_cal   calibrating metric thresholds (tolerances, eps) on SIMULATOR videos only; never used to compare models
  dev          every model comparison and decision
  final        opened once per stage, after the stage's decisions are recorded and pushed

The final pool is never built, rendered, encoded or featurised (I3D included) before it is opened. open_final() refuses
unless RNCM_OPEN_FINAL equals "<stage>:<commit of the stage decision record>", and appends every opening to
rncm/results/final_openings.jsonl. Old pools (ncm_mac val 1234 / test 4321, ncm_bidir util/dev/final) may be used only
as continuity anchors for old checkpoints, never for R-NCM decisions.
"""
import json, os, time

SEEDS = dict(metric_cal=7_103_557, dev=3_142_271)
_FINAL = 9_180_263
OLD_POOLS = {"ncm_mac.val": 1234, "ncm_mac.test": 4321, "ncm_bidir.util": 271_828, "ncm_bidir.dev": 86_420,
             "ncm_bidir.final": 13_579, "rncm_v1_val": 1234, "rncm_v1_devtest": 2468}
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "final_openings.jsonl")


class SealedPool(RuntimeError):
    pass


def seed(name):
    if name == "final":
        raise SealedPool("the final pool is sealed: use open_final(stage)")
    return SEEDS[name]


def open_final(stage):
    token = os.environ.get("RNCM_OPEN_FINAL", "")
    if not token.startswith(f"{stage}:") or len(token) <= len(stage) + 8:
        raise SealedPool(f"final pool sealed; set RNCM_OPEN_FINAL='{stage}:<decision-record commit>' to open it")
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(stage=stage, token=token, time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    return _FINAL
