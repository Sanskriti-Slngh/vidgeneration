"""Independent visual check of the generated-video readout (amendment S3-A item 4; EXPLORATORY, G-HIER s40 only).
Contexts and samples are selected by a fixed RNG (seed recorded below, chosen before looking), NOT by outcome: 8 contexts
of dev3ev 0..255, 2 nested S slots x 2 R draws each. The samples are regenerated with the exact keys of the stored
nested design, so they are the same samples; the regenerated tracked paths are checked against the stored ones.
Montage: per sample, frames t*-2..t*+4 (zoomed x3); green = known pre-contact path (frames <= t*), blue = the 36 true
outcome positions at that frame, red = the readout's tracked target, yellow = the other digit (tracked).
-> results/s3/amend/visual_GHIER_s40.png (+ .json with per-sample measures).  GPU (ledger job, small).
"""
import json, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402
import ledger  # noqa: E402
import simevents as SE  # noqa: E402
import traj3 as T  # noqa: E402
import eval3  # noqa: E402
import s3sampler as SS  # noqa: E402
import evalmetrics as E  # noqa: E402

SEL_SEED = 20_261_226
RNCM = C.RNCM
OUT = os.path.join(RNCM, "results", "s3", "amend")
Z = 3


def main():
    rng = np.random.default_rng(SEL_SEED)
    ctxs = np.sort(rng.choice(256, 8, replace=False))
    s_slots = [sorted(rng.choice(16, 2, replace=False).tolist()) for _ in ctxs]
    f_slots = [sorted(rng.choice(8, 2, replace=False).tolist()) for _ in ctxs]
    job = ledger.Job("S3-A visual readout check GHIER_s40", mem_gib=C.MEM_EVAL)
    pool = SE.dev3ev(512)
    tok = C.load_tok("A_ovr")
    gen = eval3.load_gen("hier", C.study2_gen("A_ovr"))
    stored = torch.load(os.path.join(RNCM, "runs", "s3", "eval", "GHIER_s40", "nested.pt"), weights_only=False)
    _, ctx = C.encode(tok, pool.frames[torch.as_tensor(ctxs)])
    rows, meta = [], []
    for q, i in enumerate(ctxs):
        sl = [(p, 1000 + 10 * p + f) for p in s_slots[q] for f in f_slots[q]]
        kidx = [p * 8 + f for p in s_slots[q] for f in f_slots[q]]          # row index in the stored nested layout
        c = ctx[q:q + 1].expand(len(sl), -1, -1, -1, -1)
        s_ids = torch.tensor([10 ** 6 * int(i) + a for a, _ in sl], device="cuda")
        r_ids = torch.tensor([10 ** 6 * int(i) + b for _, b in sl], device="cuda")
        codes = SS.sample(gen, "hier", c, s_ids, stored["s_seed"], stored["r_seed"], r_ids)[0]
        fr = C.decode(tok, codes)                                             # 4, 10, 64, 64
        det = E.detect(fr[:, None])[:, 0]
        tp = SE.track(pool, [int(i)], det.cpu()[None])[0].numpy()             # 4, 11, 2, 2
        st = np.asarray(stored["tracked"])[i, kidx]
        same = float(np.abs(tp - st).max())
        ev = pool.ev[int(i)]; d = ev["d"]; t = ev["t"]
        cp = T.cell_paths(pool, int(i))[:, :, d]                              # 36, 11, 2
        f = T.features(tp[:, :, d], ev)
        frames = list(range(max(5, t - 2), min(14, t + 4) + 1))
        for r in range(len(sl)):
            tiles = []
            for fr_i in frames:
                im = (fr[r, fr_i - 5].float().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(im).resize((64 * Z, 64 * Z), Image.NEAREST).convert("RGB")
                dr = ImageDraw.Draw(img)
                pt = lambda p, col, rad=3: dr.ellipse([(p[0] + 16) * Z - rad, (p[1] + 16) * Z - rad, (p[0] + 16) * Z + rad, (p[1] + 16) * Z + rad], outline=col)  # noqa: E731,E501  glyph centre = top-left + 16
                if fr_i <= t:
                    pt(ev["pre"][fr_i - 5], (0, 255, 0), 5)
                else:
                    for k in range(36):
                        pt(cp[k, fr_i - 4], (60, 120, 255), 2)
                pt(tp[r, fr_i - 4, d], (255, 0, 0), 4)
                pt(tp[r, fr_i - 4, 1 - d], (255, 220, 0), 4)
                dr.text((2, 2), f"f{fr_i}{'*' if fr_i == t else ''}", fill=(255, 255, 255))
                tiles.append(img)
            row = Image.new("RGB", (64 * Z * 7 + 260, 64 * Z), (0, 0, 0))
            for j, tl in enumerate(tiles):
                row.paste(tl, (j * 64 * Z, 0))
            dr = ImageDraw.Draw(row)
            reason = int(stored["ev_reason"][i, kidx[r]])
            txt = [f"ctx {i} S{sl[r][0]} R{sl[r][1]}", f"glyph reason {reason}", f"pre_dev {f['pre_dev'][r]:.2f}px",
                   f"v_hat ({f['v'][r][0]:.1f},{f['v'][r][1]:.1f})", f"tau_err {f['tau_err'][r]}", f"lin_res {f['lin_res'][r]:.2f}",
                   f"stored==regen {same < 0.6}"]
            for j, s in enumerate(txt):
                dr.text((64 * Z * 7 + 6, 6 + 16 * j), s, fill=(255, 255, 255))
            rows.append(row)
            meta.append(dict(ctx=int(i), s_slot=sl[r][0], r_slot=sl[r][1], glyph_reason=reason, pre_dev=float(f["pre_dev"][r]),
                             v_hat=f["v"][r].tolist(), tau_err=int(f["tau_err"][r]), lin_res=float(f["lin_res"][r]), regen_max_diff=same))
        job.tick(force=True)
    W, H = rows[0].size
    for part in range(2):
        sheet = Image.new("RGB", (W, H * 16), (0, 0, 0))
        for j, rw in enumerate(rows[16 * part:16 * (part + 1)]):
            sheet.paste(rw, (0, j * H))
        sheet.save(os.path.join(OUT, f"visual_GHIER_s40_part{part}.png"))
    json.dump(dict(selection_seed=SEL_SEED, contexts=ctxs.tolist(), s_slots=s_slots, f_slots=f_slots, samples=meta,
                   status="EXPLORATORY visual audit"), open(os.path.join(OUT, "visual_GHIER_s40.json"), "w"), indent=1)
    job.close()
    print("ok", max(m["regen_max_diff"] for m in meta))


if __name__ == "__main__":
    main()
