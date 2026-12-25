"""Study 2 visual examples (PIL; no matplotlib in the venv). Writes PNG grids to results/s2/figs/. Each row: 10 generated
frames (5..14) after the last context frame (4), 64x64 each, label on the left. Only existing outputs are drawn.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study2/make_figs_s2.py"""
import os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402

OUT = os.path.join(C.RES2, "figs")
LW, PX = 190, 64


def row_img(label, ctx_last, frames):
    """ctx_last (64,64) uint8 or None; frames (10,64,64) uint8."""
    im = Image.new("L", (LW + PX * 11 + 6, PX + 4), 255)
    ImageDraw.Draw(im).text((4, PX // 2 - 6), label, fill=0)
    if ctx_last is not None:
        im.paste(Image.fromarray(np.asarray(ctx_last, np.uint8)), (LW, 2))
    for t in range(frames.shape[0]):
        im.paste(Image.fromarray(np.asarray(frames[t], np.uint8)), (LW + 6 + PX * (t + 1), 2))
    return im


def stack(rows, title):
    W = max(r.width for r in rows)
    im = Image.new("L", (W, 18 + sum(r.height for r in rows)), 255)
    ImageDraw.Draw(im).text((4, 3), title, fill=0)
    y = 18
    for r in rows:
        im.paste(r, (0, y)); y += r.height
    return im


def sep(label=""):
    im = Image.new("L", (LW + PX * 11 + 6, 14), 230)
    ImageDraw.Draw(im).text((4, 1), label, fill=0)
    return im


def fr(path, i):
    if not os.path.exists(path):
        return None
    r = torch.load(path, weights_only=False)
    f = r.get("frames_u8")
    return None if f is None or i >= len(f) else f[i].numpy()


def u8(x):
    return (x.float().clamp(0, 1) * 255).round().byte().numpy() if x.dtype != torch.uint8 else x.numpy()


def d1_fig(arm, ctxs=(0, 1, 2, 3)):
    d = os.path.join(C.RUNS2, "d1", arm)
    if not os.path.exists(os.path.join(d, "DONE_gen")):
        return
    det = C.det2(); dev = C.dev2()
    rows = []
    for i in ctxs:
        rows.append(sep(f"det2 context {i} (future fully determined); left = context frame 4"))
        rows.append(row_img("truth", u8(det.frames[i, 4]), u8(det.frames[i, 5:])))
        for lab, f in (("gen (draft)", "det2_draft"), ("oracle k1 C3 [ORACLE]", "det2_k1_oracle_C3"), ("other k1 C3", "det2_k1_other_C3"),
                       ("random k1 C3", "det2_k1_random_C3"), ("masked k1 C3", "det2_k1_masked_C3"), ("random k1 C1", "det2_k1_random_C1"),
                       ("cnat0.5 k1 C3 [ORACLE]", "det2_k1_cnat0.5_C3")):
            x = fr(os.path.join(d, f + ".pt"), i)
            if x is not None:
                rows.append(row_img(lab, None, x))
    stack(rows, f"D1 coarse-level interventions, arm {arm} (k = 1: levels G0-G1 replaced before G2-G3 are generated)").save(os.path.join(OUT, f"d1_{arm}_det2.png"))
    free = (~dev.det.all((1, 2))).nonzero()[:, 0][:4].tolist()
    alt_fr, _ = C.alt_futures(dev, 21_001 + 7, max(free) + 1)
    rows = []
    for i in free:
        rows.append(sep(f"dev2 free context {i}; altvalid = prefix of the alternative future [ORACLE-sim]"))
        rows.append(row_img("recorded future", u8(dev.frames[i, 4]), u8(dev.frames[i, 5:])))
        rows.append(row_img("alternative future", None, u8(alt_fr[i])))
        for lab, f in (("gen (draft)", "dev2_draft"), ("altvalid k1 C3", "dev2_k1_altvalid_C3"), ("altvalid k1 C1", "dev2_k1_altvalid_C1"),
                       ("altvalid k0 C3", "dev2_k0_altvalid_C3"), ("altvalid k2 C3", "dev2_k2_altvalid_C3")):
            x = fr(os.path.join(d, f + ".pt"), i)
            if x is not None:
                rows.append(row_img(lab, None, x))
    stack(rows, f"D1 plan following, arm {arm}").save(os.path.join(OUT, f"d1_{arm}_altvalid.png"))


def arms_fig(ctxs=(0, 1, 2, 3)):
    dev = C.dev2()
    arms = ("A_ref240", "B_ref240", "B_ref240_s41", "B_flat", "B_fine", "A_att", "A_T", "A_ovr", "B_res", "B_ctxA")
    rows = []
    for i in ctxs:
        rows.append(sep(f"dev2 context {i}: one fwd2 sample per arm (controlled noise; same context)"))
        rows.append(row_img("simulator (recorded)", u8(dev.frames[i, 4]), u8(dev.frames[i, 5:])))
        for a in arms:
            x = fr(os.path.join(C.RUNS2, "eval", a, "fwd2.pt"), i)
            if x is not None:
                rows.append(row_img(a, None, x))
        x = fr(os.path.join(C.RUNS2, "eval", "B_ref240", "fwd2_nullplan.pt"), i)
        if x is not None:
            rows.append(row_img("B_ref240 null-plan decode", None, x))
    stack(rows, "Study 2 arms, 240k-video generators").save(os.path.join(OUT, "arms_fwd2.png"))


def h9_fig(arm, ctxs=(0, 1, 2, 3)):
    d = os.path.join(C.RUNS2, "h9", arm)
    if not os.path.exists(os.path.join(d, "det2_R0.pt")):
        return
    det = C.det2()
    rows = []
    for i in ctxs:
        rows.append(sep(f"det2 context {i}"))
        rows.append(row_img("truth", u8(det.frames[i, 4]), u8(det.frames[i, 5:])))
        for lab, f in (("draft (R0)", "det2_R0"), ("feedback full R8", "det2_full_feedback_R8"), ("blind full R8", "det2_full_blind_R8"),
                       ("feedback eighth R8", "det2_eighth_feedback_R8"), ("blind eighth R8", "det2_eighth_blind_R8")):
            x = fr(os.path.join(d, f + ".pt"), i)
            if x is not None:
                rows.append(row_img(lab, None, x))
    stack(rows, f"H9 controlled upward feedback, Study 1 generator {arm}").save(os.path.join(OUT, f"h9_{arm}_det2.png"))


def main():
    os.makedirs(OUT, exist_ok=True)
    for a in sys.argv[1:] or ("A", "B"):
        d1_fig(a)
        h9_fig(a)
    arms_fig()
    print("figs:", sorted(os.listdir(OUT)), flush=True)


if __name__ == "__main__":
    main()
