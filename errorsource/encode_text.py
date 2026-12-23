"""Encode the falling-ball scene prompt with Wan 2.1's official umT5-XXL text encoder, on the CPU in float32, and validate it.

    python encode_text.py --encoder <models_t5_umt5-xxl-enc-bf16.pth> --tokenizer <google/umt5-xxl> --neg-stored <umT5_wan_negative_emb.pt>

Validation: Wan's negative prompt, encoded here, must match the stored encoding made with the official code in 16-bit
(same token count, padding zero, high per-token cosine); the scene prompt must tokenise back to its own text and be finite.
-> text/fall_prompt.pt and text/negative_fp32.pt ([tokens, 4096] float32, unpadded, as Wan's pipeline passes them), text/encode_text.json
The process exits after saving, so the 23 GB encoder is released before any transformer is loaded.
"""
import argparse, gc, hashlib, json, os, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party"))
from wan.t5 import T5EncoderModel   # official Wan 2.1 t5.py and tokenizers.py, commit 9737cba, unchanged

ENCODER_SHA256 = "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d"  # Wan-AI/Wan2.1-T2V-1.3B, Hugging Face X-Linked-ETag
PROMPT = ("A brown tennis ball and an orange block fall from two clamps onto a white cushioned surface in front of a plain grey wall. "
          "The ball bounces once and comes to rest. Static camera, real footage.")
NEG = '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'  # Wan's sample_neg_prompt


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main():
    a = argparse.ArgumentParser()
    for k in ("encoder", "tokenizer", "neg_stored"): a.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    a.add_argument("--out", default=os.path.join(HERE, "text")); a = a.parse_args()
    os.makedirs(a.out, exist_ok=True); torch.set_num_threads(os.cpu_count()); R = dict(prompt=PROMPT); t0 = time.perf_counter()
    R["encoder_sha256"] = sha256(a.encoder)
    if R["encoder_sha256"] != ENCODER_SHA256: raise SystemExit(f"encoder file {R['encoder_sha256'][:16]}... is not the published file")
    enc = T5EncoderModel(text_len=512, dtype=torch.float32, device="cpu", checkpoint_path=a.encoder, tokenizer_path=a.tokenizer)
    R["load_s"] = time.perf_counter() - t0
    assert all(p.dtype == torch.float32 for p in enc.model.parameters()) and not enc.model.training
    t1 = time.perf_counter()
    with torch.no_grad(): p, n = enc([PROMPT, NEG], "cpu")
    R["encode_s"] = time.perf_counter() - t1

    ids, mask = enc.tokenizer([PROMPT], return_mask=True, add_special_tokens=True)
    L = int(mask.sum()); back = enc.tokenizer.tokenizer.decode(ids[0, :L], skip_special_tokens=True)
    stored = torch.load(a.neg_stored, map_location="cpu").float().squeeze(); Ls = int((stored.abs().sum(1) > 0).nonzero().max()) + 1
    cos = torch.nn.functional.cosine_similarity(n, stored[:Ls], dim=1) if n.shape[0] == Ls else None
    R["prompt_check"] = dict(tokens=L, rows=p.shape[0], finite=bool(torch.isfinite(p).all()), round_trip=back, round_trip_equal=back.strip() == " ".join(PROMPT.split()),
                             norm_per_token_mean=float(p.norm(dim=1).mean()), rel_diff_to_negative=float((p[:min(len(p), len(n))] - n[:min(len(p), len(n))]).norm() / n.norm()))
    R["negative_check"] = dict(tokens_here=n.shape[0], tokens_stored=Ls, stored_padding_zero=bool(not stored[Ls:].any()),
                               rel_diff=None if cos is None else float((n - stored[:Ls]).norm() / stored[:Ls].norm()),
                               min_token_cosine=None if cos is None else float(cos.min()), mean_token_cosine=None if cos is None else float(cos.mean()))
    nc = R["negative_check"]
    R["valid"] = bool(R["prompt_check"]["finite"] and R["prompt_check"]["tokens"] == p.shape[0] and nc["tokens_here"] == nc["tokens_stored"]
                      and nc["min_token_cosine"] is not None and nc["min_token_cosine"] > .98 and nc["rel_diff"] < .1)
    meta = dict(source="official umT5-XXL encoder, float32 on CPU", encoder_sha256=R["encoder_sha256"])
    torch.save(dict(embedding=p.contiguous(), text=PROMPT, **meta), os.path.join(a.out, "fall_prompt.pt"))
    torch.save(dict(embedding=n.contiguous(), text=NEG, **meta), os.path.join(a.out, "negative_fp32.pt"))
    R["total_s"] = time.perf_counter() - t0
    json.dump(R, open(os.path.join(a.out, "encode_text.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in R.items() if k != "prompt"}, indent=1, ensure_ascii=False))
    del enc, p, n, stored; gc.collect()
    if not R["valid"]: raise SystemExit("text encoding did not validate")


if __name__ == "__main__":
    main()
