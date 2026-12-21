"""Real strips (nothing generated): 1.5 s before to 4 s after the starting frame, both takes."""
import os, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from select_scenes import get; from prepare import load
T = [-1.5, -1.0, -.6, -.3, 0, .3, .6, 1.0, 2.0, 4.0]; rows = []
for s in sys.argv[2:]:
    for k in (1, 2):
        f = load(get(s, "center", k), 80); r = np.hstack([cv2.resize(f[min(len(f) - 1, 30 + int(round(t * 10)))], (184, 104), interpolation=cv2.INTER_AREA) for t in T]); cv2.rectangle(r, (184 * 4, 0), (184 * 5 - 1, 103), (0, 0, 255), 2); cv2.putText(r, f"{s} T{k}", (3, 13), 0, .42, (0, 0, 255), 1, cv2.LINE_AA); rows.append(r)
h = np.full((14, 1840, 3), 255, np.uint8); [cv2.putText(h, f"{t:+.1f} s", (i * 184 + 3, 11), 0, .4, (0, 0, 0), 1) for i, t in enumerate(T)]; cv2.imwrite(sys.argv[1], np.vstack([h] + rows), [1, 90])
