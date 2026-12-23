"""Enlarged crops of two events across the saved clean-latent estimates (reads decoded files from decode_x0hat.py only).
    python crops_x0hat.py -> results_gen_fall/crops_seed2_ball_to_block.png, crops_seed0_extra_ball.png, crops_seed1_fall.png"""
import os, cv2, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_gen_fall"); STEPS = (10, 20, 30, 35, 40, 43, 45, 47, 49)
def crops(seed, frames, y0, y1, x0, x1, name, scale=1.0):
    rows = []
    for k in STEPS:
        v = np.load(os.path.join(D, f"seed{seed}", "x0hat_all", f"step{k:02d}.npy"), mmap_mode="r")
        r = np.hstack([np.pad(cv2.resize(np.ascontiguousarray(v[t, y0:y1, x0:x1]), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), ((0, 3), (0, 3), (0, 0)), constant_values=255) for t in frames])
        r = np.hstack([np.zeros((r.shape[0], 90, 3), np.uint8), r]); cv2.putText(r, f"step {k}", (4, r.shape[0] // 2), 0, .45, (255, 255, 0), 1); rows.append(r)
    h = np.zeros((20, rows[0].shape[1], 3), np.uint8); w = rows[0].shape[1] - 90
    for i, t in enumerate(frames): cv2.putText(h, f"frame {t}", (94 + i * w // len(frames), 14), 0, .45, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(D, name), cv2.cvtColor(np.vstack([h, *rows]), cv2.COLOR_RGB2BGR))
crops(2, (0, 1, 2, 3, 4), 150, 400, 160, 400, "crops_seed2_ball_to_block.png", 0.8)
crops(0, (4, 5, 6, 7, 8), 220, 400, 260, 460, "crops_seed0_extra_ball.png", 0.9)
crops(1, (0, 2, 4, 6, 8, 10, 12), 60, 380, 380, 560, "crops_seed1_fall.png", 0.6)
print("ok")
