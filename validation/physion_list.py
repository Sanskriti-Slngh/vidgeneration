"""Everyday clips in Physion-Eval chosen by caption keywords, and the list of files in the remote archive (read by HTTP range, without downloading 25 GB)."""
import io, json, os, re, sys, zipfile, collections, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(os.path.dirname(HERE), "data", "meta", "ext"); URL = "https://huggingface.co/datasets/PhysionLabs/Physion-Eval/resolve/main/videos.zip"


class Remote(io.RawIOBase):
    def __init__(self, url):
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"})); self.url, self.n, self.p = r.geturl(), int(r.headers["Content-Range"].split("/")[1]), 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else self.p + o if w == 1 else self.n + o; return self.p

    def readinto(self, b):
        n = min(len(b), self.n - self.p)
        if n <= 0: return 0
        for k in range(5):
            try:
                d = urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={self.p}-{self.p + n - 1}"}), timeout=60).read(); break
            except Exception:
                if k == 4: raise
        b[:len(d)] = d; self.p += len(d); return len(d)


def archive():
    return zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 20))


KEY = {"door": r"\b(open|opens|opening|close|closes|closing)\b[^.]{0,40}\b(door|fridge|refrigerator|cupboard|cabinet|microwave|oven|dishwasher)\b", "drawer": r"\b(open|opens|opening|close|closes|closing|pull|pulls|pulling)\b[^.]{0,30}\bdrawer", "pour": r"\bpour(s|ing|ed)?\b", "slide": r"\b(slide|slides|sliding|push|pushes|pushing)\b", "cut": r"\b(cut|cuts|cutting|slice|slices|slicing|peel|peels|peeling)\b"}
if __name__ == "__main__":
    r = json.load(open(os.path.join(M, "physion_meta.json"))); c = collections.Counter(); g = collections.defaultdict(set)
    for x in r:
        for k, p in KEY.items():
            if re.search(p, x["caption"], re.I): c[k] += 1; g[k].add(x["filename"])
    print("clips", dict(c), "| distinct starting images", {k: len(v) for k, v in g.items()}); print(collections.Counter(x["model"] for x in r))
    n = archive().namelist(); print(len(n), n[:6]); json.dump(n, open(os.path.join(M, "physion_files.json"), "w"))
