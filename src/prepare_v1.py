"""Rapidata v1 clips (4 samples per model) of the moving-object scenes. v1 rows carry no scene or camera tag, so each clip is identified by its starting frame: the closest real starting
frame among all scenes and cameras, with a clear margin over the runner-up. -> data/meta/clips_v1.parquet"""
import concurrent.futures as cf, json, os, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import load, small
from track import START, lab, real_path

M = list(json.load(open(os.path.join(c.META, "models.json")))); S = c.scenes(); norm = lambda t: " ".join(t.lower().replace("static shot with no camera movement.", "").split())[:60]
keep = {norm(S[s]["description"]) for s in START}
v = pd.read_parquet(os.path.join(c.META, "videos.parquet")); v = v[(v.bench == "v1") & v.model.isin(M)].copy()
hit = v.prompt.map(lambda p: norm(p) in keep); print("prompts matched:", v[hit].prompt.nunique(), "clips:", hit.sum())
v = v[hit].copy(); v["scene"] = "v1"; v["view"] = "x"; v["sample"] = range(len(v)); v, bad = c.fetch(v[["scene", "view", "model", "sample", "url", "prompt"]]); print("failed", bad)
with cf.ThreadPoolExecutor(3) as ex:
    v["small"] = list(ex.map(small, [r for _, r in v.iterrows()]))
th = lambda f: cv2.GaussianBlur(lab(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA)), (0, 0), 1)
ref = {(s, w): th(load(real_path(s, w), 1)[0]) for s in START for w in c.VIEWS}


def who(p):
    f = th(load(p, 1)[0]); d = sorted((np.linalg.norm(f - g, axis=2).mean(), k) for k, g in ref.items()); return (*d[0][1], d[0][0], d[1][0])


with cf.ThreadPoolExecutor(4) as ex:
    w = list(ex.map(who, v.small))
v["scene"], v["view"], v["dist"], v["next"] = zip(*w); v["sample"] = v.groupby(["model", "scene", "view"]).cumcount()
ok = (v.dist < 6) & (v.dist < .6 * v.next); print("identified", ok.sum(), "of", len(v)); v = v[ok]; print(v.groupby(["scene", "view"]).size().to_dict())
v.to_parquet(os.path.join(c.META, "clips_v1.parquet"))
