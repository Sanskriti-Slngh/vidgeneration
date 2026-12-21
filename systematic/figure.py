"""figures/blocked_examples.jpg: real clip above a generated one, for the three scenes in which a blocked event happens anyway."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, os.path.join(ROOT, "validation"), os.path.join(ROOT, "src")]
import cv2, numpy as np, pandas as pd
import catalog as c
from prepare import load
from select_scenes import get
from sheets import CROP, strip
T = [0, .4, 1.1, 1.6, 2.3, 3.1, 4.0, 4.9]; b, w = (pd.read_csv(f"{HERE}/key_{k}.csv").set_index("code") for k in ("B2", "B2w")); R = []
def add(t, f, i, s, v):
    r = strip(f, i, CROP[s][c.VIEWS.index(v)]); h = np.full((20, r.shape[1], 3), 40, np.uint8); cv2.putText(h, t, (4, 14), 0, .45, (255, 255, 255), 1, cv2.LINE_AA); R.extend([h, r])
def real(s, v, t): add("Real: " + t, load(get(s, v, 1), 80), [30 + int(x * 10) for x in T], s, v)
def gen(k, code, t): r = k.loc[code]; add(t, load(r.small), [int(x * 30) for x in T], r.scene, r["view"])
real("dominos-with-space", "center", "the chain stops at the gap"); gen(w, "B2w00-01", "Seedance 2.5: the prompt says the left group stays upright")
real("duck-and-dominos", "center", "the chain stops at the duck"); gen(b, "B203-07", "Grok Imagine Video 1.5, ordinary prompt"); real("glass-stays-same", "left", "the tap is closed"); gen(b, "B207-04", "Pixverse V5.6, ordinary prompt: nobody opens the tap")
cv2.imwrite(os.path.join(ROOT, "figures", "blocked_examples.jpg"), np.vstack(R), [1, 92])
