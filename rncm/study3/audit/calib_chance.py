"""Study 3 gate G3 calibration (CPU): per-level unigram entropy of each Study 2 240k arm's codes on dev2 (saved
encodings runs/s2/eval/<arm>/recon_truth.pt), set against the generators' per-level CE reported in REPORT_S2 §3.1.
Writes results/s3/phase0/chance_calibration.json. Declared in PREREG_DRAFT.md G3 as calibrated on Study 2."""
import json, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); RNCM = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, RNCM)
import models as Mo  # noqa: E402
CE = {"A_ref240": [4.60, 4.06, 3.93, 4.25], "B_ref240": [5.53, 4.73, 4.84, 4.73], "A_ovr": [4.36, 3.38, 2.99, 3.05],
      "B_res": [5.51, 6.26, 6.28, 5.94]}
out = {}
for arm in sorted(os.listdir(os.path.join(RNCM, "runs", "s2", "eval"))):
    p = os.path.join(RNCM, "runs", "s2", "eval", arm, "recon_truth.pt")
    if not os.path.exists(p):
        continue
    codes = torch.load(p, weights_only=False)["codes"].long().numpy()
    H = []
    for g in range(4):
        c = np.bincount(codes[:, (Mo.GROUP_OF == g).numpy()].ravel(), minlength=1024).astype(float)
        q = c[c > 0] / c.sum(); H.append(float(-(q * np.log(q)).sum()))
    out[arm] = dict(unigram_entropy=H, n_videos=int(len(codes)))
json.dump(out, open(os.path.join(RNCM, "results", "s3", "phase0", "chance_calibration.json"), "w"), indent=1)
for k, v in out.items():
    print(k, [round(h, 2) for h in v["unigram_entropy"]])
