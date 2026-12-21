"""Prompt texts and encodings 0..N-1 of the same VidProM list, from two pipelines."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tarpeek import rng
from concurrent.futures import ThreadPoolExecutor
U = "https://huggingface.co/datasets/worstcoder/Wan_datasets/resolve/main/Wan2.1_14B_480p_16%3A9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K/shard-00000.tar"
import json
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "text_rcm"); p = 0; idx = []
for i in range(24):
    d = {}
    for _ in range(3):
        h = rng(U, p, 512); n = h[:100].split(b"\0")[0].decode(); s = int(h[124:136].strip(b"\0 "), 8); d[n.split(".", 1)[1]] = (p + 512, s); p += 512 + (s + 511) // 512 * 512
    d["prompt"] = rng(U, *d["prompt.txt"]).decode(); idx.append(d)
json.dump(idx, open(f"{H}/index.json", "w"), indent=1, ensure_ascii=False)
def get(i):
    b = rng(U, *idx[i]["embed.pt"]); open(f"{H}/{i}.pt", "wb").write(b)
list(ThreadPoolExecutor(4).map(get, range(16)))
for i, d in enumerate(idx): print(i, d["prompt"][:330])
