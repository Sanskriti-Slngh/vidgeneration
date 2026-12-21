"""Is the repackaged 16-bit file the official file, rounded? Compares byte ranges of the official 32-bit file. -> weight_check.json"""
import json, os, sys, struct, hashlib, random, zipfile, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tarpeek import rng; from check_text import bf16; import fsspec
U = "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/resolve/main/"
def header(read): n = struct.unpack("<Q", read(0, 8))[0]; return json.loads(read(8, n)), 8 + n
P = "weights/wan2.1_t2v_1.3B_bf16.safetensors"; f = open(P, "rb")
def loc(a, n): f.seek(a); return f.read(n)
L, l0 = header(loc); O, o0 = header(lambda a, n: rng(U + "diffusion_pytorch_model.safetensors", a, n)); L.pop("__metadata__", 0); O.pop("__metadata__", 0)
nm = lambda k: k.removeprefix("model.diffusion_model."); L = {nm(k): v for k, v in L.items()}; print(len(L), len(O), "same names", set(L) == set(O), "same shapes", all(L[k]["shape"] == O[k]["shape"] for k in O), {v["dtype"] for v in L.values()}, {v["dtype"] for v in O.values()}, "params", sum(int(np.prod(v["shape"])) for v in L.values()))
random.seed(0); ks = sorted(O); small = [k for k in ks if np.prod(O[k]["shape"]) < 3e6]; big = [k for k in ks if k not in small]; pick = random.sample(small, 40) + random.sample(big, 12); n = same = 0; bad = []
for k in pick:
    a, b = O[k]["data_offsets"]; m = min(b - a, 4_000_000); x = np.frombuffer(rng(U + "diffusion_pytorch_model.safetensors", o0 + a, m), np.float32); dt = L[k]["dtype"]; s = {"BF16": 2, "F16": 2, "F32": 4}[dt]; raw = loc(l0 + L[k]["data_offsets"][0], x.size * s)
    y = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32) if dt == "BF16" else np.frombuffer(raw, np.float32 if s == 4 else np.float16).astype(np.float32); z = bf16(x) if dt == "BF16" else x; e = int((y == z).sum()); n += x.size; same += e
    if e != x.size: bad.append((k, dt, e / x.size, float(np.abs(y - x).max())))
R = dict(tensors=len(pick), values=n, identical=same, not_identical=bad[:10]); print(R)
f = open("decoder/wan_2.1_vae.safetensors", "rb"); V, v0 = header(loc); V.pop("__metadata__", 0); print("decoder tensors", len(V), {v["dtype"] for v in V.values()})
by = {}
for k, v in V.items(): a, b = v["data_offsets"]; by.setdefault((b - a) // 2, []).append(k)
z = zipfile.ZipFile(fsspec.open(U + "Wan2.1_VAE.pth", block_size=2 ** 22).open()); ok = []; tot = 0
for i in range(4):  # the official file keeps all tensors back to back in four blocks: round a 24 MB piece of each and look for our tensors inside
    x = np.frombuffer(z.open(f"wanx_vae/data/{i}").read(24_000_000), np.float32); y = (bf16(x).view(np.uint32) >> 16).astype(np.uint16).tobytes()
    for k, v in V.items():
        a, b = v["data_offsets"]
        if 2000 <= b - a and y.find(loc(v0 + a, b - a)) >= 0: ok.append((k, (b - a) // 2))
big = sum(v["data_offsets"][1] - v["data_offsets"][0] >= 2000 for v in V.values()); R["decoder"] = dict(tensors_found_identical=len(ok), values=sum(n for _, n in ok), tensors_at_least_1000_values=big); print(R["decoder"], ok[:3]); json.dump(R, open("weight_check.json", "w"), indent=1)
