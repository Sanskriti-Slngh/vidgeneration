"""Study 1, S1a tokenizer diagnostics (ARCHITECTURE.md B6, EXPERIMENT_ROADMAP.md S1a). One arm per call.

  reconstruction  dev (2,048): PSNR from groups <= g (g = 0..3), per-group code usage / perplexity, rFVD (I3D, dev)
  figure          partial reconstructions (L0, L0-1, L0-2, all) under the original, 4 dev videos (results/s1/fig_partial_<arm>.png)
  pairs           4,096 held-out coupled pairs (test digits) of each kind: code changes per group (all arms); for Q arms
                  the swap-selection diagnostics (|S|, n_eff, leak, overlap between digit-0 and digit-1 events, dump token,
                  share degenerate) and where the selected tokens sit (share per group)
  swap accuracy   Q arms: decode a with the S tokens taken from b; error of the changed digit after the draw vs b's truth,
                  change of the other digit, change before the draw; recon floor = the same errors for the reconstruction of b
  influence       32 dev videos x 340 tokens x 4 random code replacements: changed-area share, frames touched, share of the
                  change inside the most affected digit's 32x32 window (true positions)
  composition     Q arms: 512 quadruples; compose x00 with S(00,10) from x10 and S(00,01) from x01, compare with x11
Writes results/s1/tokdiag_<arm>.json. usage: venv python rncm/s1_tokdiag.py --arm C
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import evalmetrics as E  # noqa: E402
import splits, ledger, swap_select  # noqa: E402
from train_gen import load_tok  # noqa: E402

dev = torch.device("cuda")
RES = os.path.join(HERE, "results", "s1")


def psnr(a, b):
    return 10 * torch.log10(1.0 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))


def batched(fn, *xs, bs=128):
    outs = [fn(*[x[i:i + bs] for x in xs]) for i in range(0, len(xs[0]), bs)]
    if isinstance(outs[0], (list, tuple)):
        return [torch.cat(o) for o in zip(*outs)]
    return torch.cat(outs)


def strip(frames):
    T = frames.shape[0]
    row = np.full((64, T * 66, 3), 255, np.uint8)
    for t in range(T):
        f = (frames[t].clamp(0, 1).cpu().float().numpy() * 255).astype(np.uint8)
        row[:, t * 66:t * 66 + 64] = np.stack([f] * 3, -1)
    return row


def figure(rows, labels, path):
    W = 130 + max(r.shape[1] for r in rows)
    H = sum(r.shape[0] + 4 for r in rows)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    y = 0
    for r, lab in zip(rows, labels):
        img.paste(Image.fromarray(r), (130, y))
        d.text((4, y + 26), lab, fill=(0, 0, 0))
        y += r.shape[0] + 4
    img.save(path)


def digit_err(det, truth):
    """det (N, T, 2, 2) unordered detections, truth (N, T, 2, 2) ordered -> per digit error (N, T, 2) under the
    assignment that fits the truth best in that frame."""
    e0 = (det - truth).norm(dim=-1)
    e1 = (det.flip(2) - truth).norm(dim=-1)
    use0 = e0.sum(-1) <= e1.sum(-1)
    return torch.where(use0[..., None], e0, e1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices="ABCD")
    ap.add_argument("--tok", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    job = ledger.Job(f"S1a tokdiag {a.arm}{a.tag}")
    os.makedirs(RES, exist_ok=True)
    t0 = time.time()
    tok = load_tok(a.arm, a.tok)
    Q = tok.kind == "Q"
    ev = S.EvalSet.cached("dev", splits.seed("dev"), 2048, 64, "train", 16)
    x = ev.frames[:, 5:].to(dev)
    out = dict(arm=a.arm)
    with torch.autocast("cuda", dtype=torch.float16):
        codes = batched(lambda v: tok.encode(v), x)
    rec = {}
    out["psnr_upto"] = []
    for g in range(4):
        with torch.autocast("cuda", dtype=torch.float16):
            r = batched(lambda *c: tok.decode(list(c), upto=g).float(), *codes)
        rec[g] = r
        out["psnr_upto"].append(round(float(psnr(r, x).mean()), 3))
    out["psnr_gain_per_group"] = [out["psnr_upto"][0]] + [round(out["psnr_upto"][g] - out["psnr_upto"][g - 1], 3) for g in range(1, 4)]
    out["usage"], out["perplexity"] = [], []
    for g in range(4):
        h = torch.bincount(codes[g].flatten(), minlength=Mo.VOCAB).float(); p = h / h.sum()
        out["usage"].append(int((h > 0).sum()))
        out["perplexity"].append(round(float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), 1))
    # rFVD
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ncm_mac", "src"))
    from fvd import I3DFeatures, frechet
    real_p = os.path.join(HERE, "runs", "evalsets", "dev_i3d_real2048.npy")
    i3d = I3DFeatures(dev)
    real_f = np.load(real_p)
    out["rfvd"] = round(frechet(i3d(rec[3].cpu()), real_f), 2)
    rows, labels = [], []
    for i in range(4):
        rows += [strip(x[i])] + [strip(rec[g][i]) for g in range(4)]
        labels += [f"dev {i} original", "L0", "L0-1", "L0-2", "all (L0-3)"]
    figure(rows, labels, os.path.join(RES, f"fig_partial_{a.arm}{a.tag}.png"))
    job.tick(force=True)
    # pairs
    vsrc = S.Source(splits.seed("dev") + 11, train=False)
    for kind in ("single", "rand"):
        pa, pb, info = vsrc.pairs(4096, kind)
        pos_a, pos_b = [torch.as_tensor(p).float() for p in vsrc.last_pos]
        pa, pb = pa[:, 5:].to(dev), pb[:, 5:].to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            ca, cb = batched(lambda v: tok.encode(v), pa), batched(lambda v: tok.encode(v), pb)
        r = dict(changed_codes_per_group=[round(float((u != v).float().sum(1).mean()), 2) for u, v in zip(ca, cb)],
                 changed_share_per_group=[round(float((u != v).float().mean()), 4) for u, v in zip(ca, cb)])
        if Q:
            za = batched(lambda v: tok.embed(v).float(), pa); zb = batched(lambda v: tok.embed(v).float(), pb)
            delta = (za - zb).pow(2).sum(-1).cpu().numpy()
            Sel = swap_select.midpoint_select(delta)
            r["swap_diag"] = swap_select.diagnostics(delta, Sel, info[:, 0] if kind == "single" else None)
            r["selected_share_by_group"] = [round(float(Sel[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].sum() / max(Sel.sum(), 1)), 4) for g in range(4)]
            r["delta_mass_share_by_group"] = [round(float(delta[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].sum() / delta.sum()), 4) for g in range(4)]
            if kind == "single":
                St = torch.as_tensor(Sel, device=dev)
                sw = batched(lambda u, v, s: torch.sigmoid(tok.dec_from_q(tok.vq(torch.where(s[..., None], v, u), update=False)[0]).float()), za, zb, St)
                with torch.autocast("cuda", dtype=torch.float16):
                    rb = batched(lambda *c: tok.decode(list(c)).float(), *cb)
                d_sw, d_rb = E.detect(sw[:, None])[:, 0], E.detect(rb[:, None])[:, 0]
                tb, ta = pos_b[:, 5:], pos_a[:, 5:]
                after = (torch.arange(5, 15)[None] > torch.as_tensor(info[:, 1])[:, None])          # N, 10
                dg = torch.as_tensor(info[:, 0]).long()
                ar = torch.arange(len(dg))
                e_sw, e_rb = digit_err(d_sw, tb), digit_err(d_rb, tb)                              # N, 10, 2
                chg = lambda e: e[ar, :, dg]                                                       # changed digit
                oth = lambda e: e[ar, :, 1 - dg]
                r["swap_acc"] = dict(
                    changed_digit_after_px=round(float(chg(e_sw)[after].mean()), 3),
                    changed_digit_after_floor_px=round(float(chg(e_rb)[after].mean()), 3),
                    other_digit_px=round(float(oth(e_sw).mean()), 3), other_digit_floor_px=round(float(oth(e_rb).mean()), 3),
                    before_draw_px=round(float(e_sw[~after].mean()), 3) if (~after).any() else None,
                    before_draw_floor_px=round(float(e_rb[~after].mean()), 3) if (~after).any() else None,
                    swap_psnr_vs_b=round(float(psnr(sw, pb).mean()), 3), recon_psnr_b=round(float(psnr(rb, pb).mean()), 3),
                    no_swap_changed_digit_after_px=round(float(chg(digit_err(E.detect(batched(lambda *c: tok.decode(list(c)).float(), *ca)[:, None])[:, 0], tb))[after].mean()), 3))
        out[f"pairs_{kind}"] = r
        job.tick(force=True)
    # influence maps
    xs = x[:32]
    cs = [c[:32] for c in codes]
    with torch.autocast("cuda", dtype=torch.float16):
        base = tok.decode(cs).float()
    pos = ev.pos[:32, 1:]  # frames 5..14
    win = torch.zeros(32, 10, 2, 64, 64, device=dev)
    for d in range(2):
        for t in range(10):
            for i in range(32):
                px, py = int(pos[i, t, d, 0]), int(pos[i, t, d, 1])
                win[i, t, d, py:py + 32, px:px + 32] = 1
    flat = torch.cat(cs, 1)
    infl = dict(area=torch.zeros(340), frames=torch.zeros(340), digit_share=torch.zeros(340))
    g = torch.Generator(device=dev).manual_seed(0)
    for tokn in range(Mo.N_TOK):
        rep = flat.repeat(4, 1)
        rep[:, tokn] = torch.randint(0, Mo.VOCAB, (rep.shape[0],), device=dev, generator=g)
        with torch.autocast("cuda", dtype=torch.float16):
            dvid = tok.decode(Mo.split_codes(rep)).float()
        diff = (dvid - base.repeat(4, 1, 1, 1)).abs()                      # 128, 10, 64, 64
        big = diff > 0.1
        infl["area"][tokn] = big.float().mean()
        infl["frames"][tokn] = (big.flatten(2).sum(-1) >= 4).float().sum(1).mean()
        w = win.repeat(4, 1, 1, 1, 1)
        inside = (diff[:, :, None] * w).sum((1, 3, 4))                     # 128, 2
        infl["digit_share"][tokn] = (inside.max(1).values / diff.sum((1, 2, 3)).clamp_min(1e-6)).clamp(max=1).mean()
    out["influence_by_group"] = {k: [round(float(v[Mo.OFFS[q]:Mo.OFFS[q + 1]].mean()), 4) for q in range(4)] for k, v in infl.items()}
    job.tick(force=True)
    if Q:
        fq, pq = S.Source(splits.seed("dev") + 13, train=False).quads(512)
        fq = fq[:, :, 5:].to(dev)
        z = [batched(lambda v: tok.embed(v).float(), fq[:, j]) for j in range(4)]
        S1 = torch.as_tensor(swap_select.midpoint_select((z[0] - z[1]).pow(2).sum(-1).cpu().numpy()), device=dev)
        S2 = torch.as_tensor(swap_select.midpoint_select((z[0] - z[2]).pow(2).sum(-1).cpu().numpy()), device=dev)
        comp = torch.where(S2[..., None], z[2], torch.where(S1[..., None], z[1], z[0]))
        dec = lambda zz: batched(lambda u: torch.sigmoid(tok.dec_from_q(tok.vq(u, update=False)[0]).float()), zz)
        y_comp, y11, y00 = dec(comp), dec(z[3]), dec(z[0])
        t11 = torch.as_tensor(pq[:, 3, 5:]).float()
        e = lambda y: float(digit_err(E.detect(y[:, None])[:, 0], t11).mean())
        out["composition"] = dict(n=512, psnr_vs_x11=round(float(psnr(y_comp, fq[:, 3]).mean()), 3),
                                  floor_psnr_recon_x11=round(float(psnr(y11, fq[:, 3]).mean()), 3),
                                  no_edit_psnr_x00_vs_x11=round(float(psnr(y00, fq[:, 3]).mean()), 3),
                                  pos_err_px=round(e(y_comp), 3), floor_pos_err_px=round(e(y11), 3), no_edit_pos_err_px=round(e(y00), 3),
                                  overlap_S1_S2_jaccard=round(float(swap_select.jaccard(S1.cpu().numpy(), S2.cpu().numpy()).mean()), 3))
    out["sec"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(RES, f"tokdiag_{a.arm}{a.tag}.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    job.close()


if __name__ == "__main__":
    main()
