"""Consolidated comparison of the generation batch (reads saved results only; runs nothing).

    python consolidate_gen.py   -> results_gen_fall/consolidated.md, consolidated.json, comparison.png

Categories per video (automatic, provisional until the pictures are checked):
  tracker failure      the colour tracker could not follow the ball: physics undetermined, needs visual inspection
  physical flags       on the frames where the ball was followed: jump > 1.5 diameters, size outside 0.7-1.3 of median, still moving at the end
                       (the flags fixed in gen_fall.py before the first run)
  candidate valid      followed throughout, no physical flag
Raw latent distance is reported next to two physically valid real alternatives and is not used for the categories.
"""
import glob, json, os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_gen_fall"); T = os.path.join(HERE, "results_step2_pilot")
TRACKER = ("ball not found", "ball not followed", "no ball-coloured region")


def split(flags):
    tr = [f for f in flags if f.startswith(TRACKER)]; return tr, [f for f in flags if f not in tr]


def main():
    batch = json.load(open(os.path.join(D, "batch.json"))); runs = {r["seed"]: r for r in batch["runs"]}
    G = {}
    for d in sorted(glob.glob(os.path.join(D, "seed*"))):
        s = int(os.path.basename(d)[4:]); f = os.path.join(d, "gen.json")
        G[s] = json.load(open(f)) if os.path.exists(f) else None
    L = ["# Falling ball: three generations vs the real clip\n", f"Prompt: {next(g for g in G.values() if g)['text']}\n" if any(G.values()) else "",
         "Settings (identical for every seed): 832x480, 17 frames, 50 UniPC steps, shift 8, guidance 6, float32.\n", "## Technical validation\n",
         "| seed | exit | seconds | passed | failed checks |", "|---|---|---|---|---|"]
    for s, r in sorted(runs.items()):
        L.append(f"| {s} | {r['exit']} | {r['seconds']:.0f} | {'yes' if r['passed'] else '**NO**'} | {[k for k, v in r['checks'].items() if not v] or '-'} |")
    if batch.get("stopped"): L.append(f"\nBatch stopped: {batch['stopped']}")

    ok = {s: g for s, g in G.items() if g}
    if ok:
        g0 = next(iter(ok.values()))["latent"]
        L += ["\n## Raw latent distance to the real clip's latent (relative L2; not a failure measure)\n",
              "| latent | overall | per latent frame 0 / 1 (landing, bounce) / 2 / 3 / 4 | std vs real |", "|---|---|---|---|"]
        for k, v in g0["references_vs_truth"].items():
            L.append(f"| real, {k} (valid alternative) | {v:.3f} | " + " / ".join(f"{x:.3f}" for x in g0["references_vs_truth_per_frame"][k]) + " | - |")
        for s, g in ok.items():
            l = g["latent"]; L.append(f"| generated, seed {s} | {l['generated_vs_truth']:.3f} | " + " / ".join(f"{x:.3f}" for x in l["generated_vs_truth_per_frame"])
                                     + f" | {l['statistics']['generated_std'] / l['statistics']['truth_std']:.2f} |")
        L += ["\n## Ball motion (existing colour tracker, ball colour from the original; y in pixels, 480 high)\n",
              "| video | followed | lowest point frame | impact frame | largest jump (diameters) | size range (x median) | moved in last 6 frames px | y at frames 0, 1, 2, 3, 4, 8, 16 |",
              "|---|---|---|---|---|---|---|---|"]
        rows = [("original", ok[next(iter(ok))]["physics"]["original"]), ("oracle", ok[next(iter(ok))]["physics"]["oracle"])] + [(f"seed {s}", g["physics"]["generated"]) for s, g in ok.items()]
        for n, p in rows:
            if "y" not in p: L.append(f"| {n} | {p.get('found', 0)} / {p.get('of', 17)} | - | - | - | - | - | - |"); continue
            y = [p["y"][t] for t in (0, 1, 2, 3, 4, 8, 16)]
            L.append(f"| {n} | {p['found']} / {p['of']} | {p['lowest_point_frame']} | {p['event_frame']} | {p['max_step_diameters']:.2f} | "
                     f"{p['area_ratio_min_max'][0]:.2f}-{p['area_ratio_min_max'][1]:.2f} | {p['drift_last_6_frames_px']:.1f} | {', '.join('-' if v is None else f'{v:.0f}' for v in y)} |")
        L += ["\n## Categories (automatic, provisional until the pictures are checked)\n", "| video | tracker failures | physical flags | category |", "|---|---|---|---|"]
        C = {}
        for n, p in rows:
            tr, ph = split(p.get("flags", []))
            cat = "undetermined (tracker failure): check visually" if tr else "physical flags: check visually" if ph else "candidate valid outcome"
            C[n] = dict(tracker=tr, physical=ph, category=cat); L.append(f"| {n} | {tr or '-'} | {ph or '-'} | {cat} |")
        L += ["\n## How the scene forms (clean-latent estimate vs final latent and vs the real latent)\n", "| seed | step (sigma): estimate-to-final / estimate-to-real |", "|---|---|"]
        for s, g in ok.items():
            L.append(f"| {s} | " + "; ".join(f"{st['step']} ({st['sigma']:.2f}): {st['x0hat_vs_final']:.2f} / {st['x0hat_vs_truth']:.2f}" for st in g["steps"] if "x0hat_vs_final" in st) + " |")

        # comparison picture: rows = frames, columns = original, oracle, each seed
        orig, orac = np.load(os.path.join(T, "original.npy")), np.load(os.path.join(T, "oracle.npy"))
        vids = [("original", orig), ("oracle", orac)] + [(f"seed {s}", np.load(os.path.join(D, f"seed{s}", "generated.npy"))) for s in ok if os.path.exists(os.path.join(D, f"seed{s}", "generated.npy"))]
        sm = lambda f: cv2.resize(f, (312, 180), interpolation=cv2.INTER_AREA); out = []
        for t in (0, 1, 2, 3, 4, 6, 8, 12, 16):
            r = np.hstack([np.pad(sm(v[t]), ((0, 0), (0, 4), (0, 0)), constant_values=255) for _, v in vids]); cv2.putText(r, f"t={t}", (4, 14), 0, .45, (255, 255, 0), 1); out.append(r)
        head = np.zeros((20, out[0].shape[1], 3), np.uint8)
        for i, (n, _) in enumerate(vids): cv2.putText(head, n, (6 + i * 316, 14), 0, .45, (255, 255, 255), 1)
        cv2.imwrite(os.path.join(D, "comparison.png"), cv2.cvtColor(np.vstack([head, *out]), cv2.COLOR_RGB2BGR))
        json.dump(dict(batch=batch, categories=C), open(os.path.join(D, "consolidated.json"), "w"), indent=1)
    open(os.path.join(D, "consolidated.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
