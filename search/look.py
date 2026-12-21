"""What is in each candidate dataset: README start, file types, example names. Read only, no videos."""
import json, re, sys, collections, concurrent.futures as cf, urllib.request
def get(u):
    try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=60).read().decode("utf8", "replace")
    except Exception as e: return "ERR " + str(e)
def one(d):
    r = get(f"https://huggingface.co/datasets/{d}/raw/main/README.md"); i = get(f"https://huggingface.co/api/datasets/{d}")
    try: f = [x["rfilename"] for x in json.loads(i)["siblings"]]
    except Exception: f = []
    ext = collections.Counter(x.rsplit(".", 1)[-1] for x in f); dirs = collections.Counter("/".join(x.split("/")[:2]) for x in f)
    return f"\n===== {d}\nfiles {len(f)} {dict(ext.most_common(5))}\ndirs {dirs.most_common(8)}\nexamples {f[1:4]} {f[-3:]}\n" + re.sub(r"\n\s*\n+", "\n", re.sub(r"^---.*?---", "", r, flags=re.S))[:900]
with cf.ThreadPoolExecutor(8) as ex: print("\n".join(ex.map(one, sys.argv[1:])))
