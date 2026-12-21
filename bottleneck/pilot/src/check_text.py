"""Do the ready-made encodings match what Wan's own text encoder would give the model? -> text_check.json"""
import json, os, zipfile, numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NEG = '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'
def pt(p):
    """bfloat16 tensor of a torch zip file, read as raw bytes without unpickling."""
    z = zipfile.ZipFile(os.path.join(HERE, p)); k = z.read("archive/data.pkl"); assert b"BFloat16Storage" in k and z.read("archive/byteorder") == b"little"; b = np.frombuffer(z.read("archive/data/0"), np.uint16); return (b.astype(np.uint32) << 16).view(np.float32).reshape(512, 4096)
def bf16(x):
    """round to nearest, ties to even, as torch does"""
    u = x.view(np.uint32); return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)
if __name__ == "__main__":
    import pyarrow.parquet as pq; from tokenizers import Tokenizer; os.chdir(HERE)
    tok = Tokenizer.from_file("tokenizer/tokenizer.json"); R = {}
    idx = json.load(open("text_rcm/index.json")); fv = pq.read_table("text_fastvideo/chunk0.parquet").to_pylist()
    ln = lambda e: int((np.abs(e).sum(1) > 0).sum())
    n = pt("text_neg/umT5_wan_negative_emb.pt"); t = tok.encode(NEG); print("negative: tokens of official text", len(t.ids), "rows used", ln(n), "padding zero", not n[len(t.ids):].any(), "ids tail", t.ids[-3:]); R["negative"] = dict(tokens=len(t.ids), rows=ln(n))
    for i in range(16):
        e = pt(f"text_rcm/{i}.pt"); t = tok.encode(idx[i]["prompt"]); L = len(t.ids); r = dict(tokens=L, rows=ln(e), padding_zero=not e[L:].any(), ascii=idx[i]["prompt"].isascii())
        if i < len(fv):
            f = np.frombuffer(fv[i]["text_embedding_bytes"], np.float32).reshape(512, 4096); r["fv_rows"] = ln(f); r["same_text"] = fv[i]["caption"] == idx[i]["prompt"]; r["fv_is_16bit"] = bool((bf16(f) == f).all()); a, b = e[:L], f[:L]; r["identical"] = bool((a == b).all()); r["share_equal_rounded"] = round(float((bf16(b) == a).mean()), 4); r["rel_diff"] = float(np.linalg.norm(a - b) / np.linalg.norm(b)); r["min_token_cosine"] = float(((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).min())
            o = np.frombuffer(fv[(i + 1) % 8]["text_embedding_bytes"], np.float32).reshape(512, 4096); m = min(L, ln(o)); r["rel_diff_other_prompt"] = float(np.linalg.norm(a[:m] - o[:m]) / np.linalg.norm(o[:m]))
        R[i] = r; print(i, r)
    json.dump(R, open("text_check.json", "w"), indent=1)
