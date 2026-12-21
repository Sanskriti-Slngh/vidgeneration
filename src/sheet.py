"""Contact sheets: one row per clip, columns = equally spaced times. usage: python src/sheet.py out.png cols width clip [clip ...]"""
import os, sys
import cv2
import numpy as np


def frames(path, times, w):
    c = cv2.VideoCapture(path); n, fps = int(c.get(7)), c.get(5); out = []
    for t in times:
        c.set(1, min(n - 1, int(round(t * fps)))); ok, f = c.read()
        out.append(cv2.resize(f, (w, int(w * 9 / 16)), interpolation=cv2.INTER_AREA) if ok else np.zeros((int(w * 9 / 16), w, 3), np.uint8))
    return out


def sheet(paths, out, cols=8, w=240, labels=None, t0=0.0, t1=4.9):
    ts = np.linspace(t0, t1, cols); rows = []
    for i, p in enumerate(paths):
        r = np.hstack(frames(p, ts, w)); cv2.rectangle(r, (0, 0), (w - 1, 16), (0, 0, 0), -1)
        cv2.putText(r, (labels[i] if labels else os.path.basename(p).replace("__0.mp4", ""))[:38], (3, 12), 0, 0.4, (255, 255, 255), 1, cv2.LINE_AA); rows.append(r)
    h = np.zeros((16, w * cols, 3), np.uint8)
    for j, t in enumerate(ts):
        cv2.putText(h, f"{t:.1f} s", (j * w + 3, 12), 0, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out, np.vstack([h] + rows))


if __name__ == "__main__":
    sheet(sys.argv[4:], sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
