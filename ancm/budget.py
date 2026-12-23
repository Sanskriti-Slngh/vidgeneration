"""A-NCM study: parameter counts, FLOPs per video and GPU-hour estimates for every arm (DESIGN.md sections 6 and 9).
CPU only. Real modules are instantiated for parameter counts (ncm_mac/src: Encoder, Decoder, Transformer).
Conv FLOPs come from torch's FlopCounterMode. Transformer FLOPs are analytic: 2 FLOPs per multiply-add.
- linear layers: 2 * (block linear params) * tokens
- attention: 4 * D * (allowed query-key pairs) per layer (QK^T and AV)
Training = 3 x forward (backward ~ 2 x forward).
usage: CUDA_VISIBLE_DEVICES=-1 python ancm/budget.py  -> prints and writes ancm/results/budget.json
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ncm_bidir"))
import paths  # noqa: E402,F401  (adds ncm_mac/src and the torchvision shim)
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
from tokenizer import Encoder, Decoder  # noqa: E402
from common import Transformer  # noqa: E402

N = [1, 8, 27, 64, 125, 216, 392, 640]          # concepts per level (same counts as NCM's joint schedule)
K, S = len(N), sum(N)                             # 8 levels, 1473 concepts
P_CTX, P_TGT = 5 * 64, 10 * 64                    # context / target patch tokens (8x8 patches of 64x64 frames)
D, V_FSQ, V_VQ = 256, 1000, 1024              # generator width, FSQ codes per level, VQ codes (arm A)
DT, LT = 192, 3                                 # tokenizer transformer width and layers (encoder and decoder each)
ENC_CH, DEC_CH = (32, 64, 128, 128), (128, 128, 64, 32)
cum = [sum(N[:k + 1]) for k in range(K)]          # concepts in levels <= k
cum_prev = [0] + cum[:-1]                         # concepts in levels < k

# measured on CPU with ncm_mac/src/flops.py (existing arm A; tokenizer tok_joint)
A_MEAS = dict(gen_params_M=6.89, gen_train_GF=76.46, gen_infer_GF=26.51, tok_params_M=5.62, tok_train_GF=50.59,
              tok_enc_fwd_GF_10f=6.84, tok_dec_fwd_GF=9.52)
# TITAN RTX: NCM-size generator, batch 16, fp16 autocast, 0.151 s/step including encoding of the 15 frames
# (ncm_bidir/results/profile.json, norev_fp16) -> 16 * (76.5 + ~10) GFLOP / 0.151 s
R_EFF = {"conservative (measured anchor)": 16 * (76.46 + 10.3) / 0.151 / 1e3, "optimistic": 15.0}   # TFLOP/s


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def conv_flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


def tf(layers, tokens, pairs, d=D):
    """forward GFLOP of `layers` pre-LN blocks at width d over `tokens` tokens and `pairs` allowed attention pairs."""
    lin = 12 * d * d                                # qkv 3d^2 + proj d^2 + mlp 8d^2 multiply-adds per token
    return layers * (2 * lin * tokens + 4 * d * pairs) / 1e9


def block_params(layers, d=D):
    return n_params(Transformer(d, layers, 4))


# ---------------------------------------------------------------- pair counts of every attention pattern
def pairs_two_stream(prefix=P_CTX):
    """NCM-equivalent generator for ungridded concepts (arms A-bc, B, C, and the tokenizer's predictor).
    prefix <-> prefix; code stream level j -> prefix + code levels <= j; query stream level k -> prefix + code levels < k + itself."""
    p = prefix * prefix
    code = sum(N[j] * (prefix + cum[j]) for j in range(K))
    query = sum(N[k] * (prefix + cum_prev[k] + N[k]) for k in range(K))
    return p + code + query, prefix + 2 * S


def pairs_single_causal(prefix=P_CTX):
    """D, advance mode: one stream, level k -> prefix + levels <= k (cacheable across passes)."""
    return prefix * prefix + sum(N[k] * (prefix + cum[k]) for k in range(K)), prefix + S


def pairs_single_full(present=K, prefix=P_CTX):
    """D, revise mode: one stream, every present concept -> prefix + all present concepts."""
    c = cum[present - 1]
    return prefix * prefix + c * (prefix + c), prefix + c


def pairs_concept_encoder():
    """Tokenizer encoder: patches <-> patches; per level, embeddings of quantized level k-1 and queries of level k
    attend to patches + quantized embeddings of levels < k (+ own level for queries)."""
    p = P_TGT * P_TGT
    emb = sum(N[j] * (P_TGT + cum[j]) for j in range(K - 1))      # quantized embeddings of levels 0..K-2
    qry = sum(N[k] * (P_TGT + cum_prev[k] + N[k]) for k in range(K))
    return p + emb + qry, P_TGT + cum[K - 2] + S


def pairs_concept_decoder(levels=K):
    c = cum[levels - 1]
    return P_TGT * (P_TGT + c) + c * c, P_TGT + c


def main():
    out = {"levels": N, "concepts": S, "D": D}
    # ---- parameters
    enc, dec = Encoder(d_lat=DT, ch=ENC_CH), Decoder(d_lat=DT, ch=DEC_CH)
    p_enc, p_dec = n_params(enc), n_params(dec)
    tok_new = dict(patch_encoder_conv=p_enc, concept_encoder_3L=block_params(LT, DT), concept_decoder_3L=block_params(LT, DT),
                   conv_decoder=p_dec, slot_and_pos_embeddings=(S + P_TGT) * DT, fsq_projections=K * (DT * 4 + 4 + 4 * DT + DT),
                   predictor_2L_two_stream_training_only=block_params(2, DT) + K * V_FSQ * DT + S * DT + DT * DT)
    tok_new["total_without_predictor"] = sum(v for k, v in tok_new.items() if not k.startswith("predictor"))
    gen_two = dict(blocks_6L=block_params(6), tied_code_embedding_and_heads=K * V_FSQ * D, slot_embeddings=S * D,
                   prefix_proj=D * D + D, query_type=D)
    gen_two["total"] = sum(gen_two.values())
    gen_d = dict(gen_two, mask_and_mode_embeddings=(K + 2) * D)
    gen_d["total"] = sum(v for k, v in gen_d.items() if k != "total")
    out["params"] = {"A_original_tokenizer": int(A_MEAS["tok_params_M"] * 1e6), "new_tokenizer": tok_new,
                     "A_generator_measured": int(A_MEAS["gen_params_M"] * 1e6), "two_stream_generator(A-bc,B,C)": gen_two,
                     "revision_generator(D)": gen_d, "policy_mlp": 40 * 128 + 128 + 128 * 128 + 128 + 128 * 20 + 20 + 128 + 1}

    # ---- FLOPs per video (GFLOP)
    x15, x10 = torch.rand(1, 15, 64, 64), torch.rand(1, 10, 64, 64)
    f_enc15, f_enc10 = conv_flops(lambda: enc(x15)), conv_flops(lambda: enc(x10))
    f_dec = conv_flops(lambda: dec(torch.randn(1, DT, 10, 8, 8)))
    pe, te = pairs_concept_encoder()
    pd_full, td_full = pairs_concept_decoder(K)
    f_cenc = tf(LT, te, pe, DT)
    f_cdec = tf(LT, td_full, pd_full, DT) + f_dec
    mean_prefix = sum(tf(LT, *reversed(pairs_concept_decoder(k)), DT) for k in range(1, K + 1)) / K + f_dec
    p2, t2 = pairs_two_stream()
    f_pred = tf(2, t2, p2, DT) + 2 * S * DT * V_FSQ / 1e9
    tok_fwd = f_enc15 + f_cenc + f_pred + f_cdec + mean_prefix + f_cdec          # full decode + prefix decode + APR decode
    out["flops_GF"] = {"conv_patch_encoder_15f": f_enc15, "conv_patch_encoder_10f": f_enc10, "conv_decoder": f_dec,
                       "concept_encoder_3L": f_cenc, "concept_decoder_full": f_cdec, "concept_decoder_mean_prefix": mean_prefix,
                       "predictor_2L": f_pred, "tokenizer_train_per_video": 3 * tok_fwd,
                       "tokenizer_encode_only_per_video(target+context)": f_enc15 + f_cenc}
    heads = 2 * S * D * V_FSQ / 1e9
    g2_fwd = tf(6, t2, p2) + heads
    pc, tc = pairs_single_causal()
    pf, tfull = pairs_single_full()
    d_adv = tf(6, tc, pc) + heads
    d_rev = tf(6, tfull, pf) + heads
    # D training mixture: 50% advance states (frontier uniform over levels: on average half the hierarchy present, causal mask),
    # 50% revise states (present levels uniform 1..K, full mask); 25% of revise states after warm-up are on-policy drafts
    # (8 cached advance passes, no grad, ~ one d_adv forward) -> amortized 0.125 * d_adv; 20% of revise states use an alternative
    # simulator future encoded by the frozen tokenizer (0.1 * encode).
    adv_mean = sum(tf(6, *reversed(pairs_single_causal_upto(k))) for k in range(1, K + 1)) / K + heads
    rev_mean = sum(tf(6, *reversed(pairs_single_full(k))) for k in range(1, K + 1)) / K + heads
    enc_only = f_enc15 + f_cenc
    # on-policy targets: the nearest of 4 simulator futures, each encoded by the frozen tokenizer (12.5% of examples)
    d_train = 3 * (0.5 * adv_mean + 0.5 * rev_mean) + 0.125 * d_adv + 0.125 * 4 * enc_only + 0.1 * enc_only + f_enc15 / 3
    out["flops_GF"].update({"two_stream_generator_fwd": g2_fwd, "two_stream_generator_train": 3 * g2_fwd + f_enc15 / 3,
                            "D_advance_full_hierarchy_fwd(cached)": d_adv, "D_revise_pass_full_hierarchy": d_rev,
                            "D_train_mixture": d_train, "A_generator_train_measured": A_MEAS["gen_train_GF"] + A_MEAS["tok_enc_fwd_GF_10f"] / 2})
    out["inference_GF_per_video"] = {"A (8 passes, measured)": A_MEAS["gen_infer_GF"], "A-bc/B/C (8 passes, KV cache)": g2_fwd,
                                     "D forward only (8 cached advance passes)": d_adv, "each D revise pass (full hierarchy)": d_rev,
                                     "concept decode (new tokenizer)": f_cdec, "decode (tok_joint, measured)": A_MEAS["tok_dec_fwd_GF"]}

    # ---- GPU-hours
    V_TOK = 300_000                      # videos per tokenizer run; C branches from B's checkpoint at 30%
    V_GEN_REF = 480_000                  # videos for the two-stream arms; every generator arm gets the same FLOPs
    F_GEN = V_GEN_REF * out["flops_GF"]["two_stream_generator_train"]                 # GFLOP per generator run
    vids = {"A": F_GEN / out["flops_GF"]["A_generator_train_measured"], "A-bc": V_GEN_REF, "B": V_GEN_REF, "C": V_GEN_REF,
            "D": F_GEN / d_train}
    rl_GF = 20_000 * (6 * d_rev + d_adv + f_cdec + 5) + 1_000 * 30 * d_rev            # PPO episodes + gate/headroom checks
    eval_GF_arm = (2048 + 2560 + 10_240 + 8 * 1024) * (d_adv + 2 * d_rev + f_cdec)    # test FVD + best@10 + physics/diversity + val decoding grid
    F_TOK = V_TOK * out["flops_GF"]["tokenizer_train_per_video"]
    jobs = {"tokenizer A* (tok_joint recipe retrained to the same FLOPs: %d videos)" % (F_TOK / A_MEAS["tok_train_GF"]): F_TOK,
            "tokenizer B (300k videos)": F_TOK,
            "tokenizer C (70% of 300k, branches from B at 30%)": 0.7 * V_TOK * out["flops_GF"]["tokenizer_train_per_video"],
            "code caches B, C (480k videos each) and A-bc": 2 * V_GEN_REF * enc_only + V_GEN_REF * A_MEAS["tok_enc_fwd_GF_10f"]}
    for seed in (1, 2):
        for arm in ("A", "A-bc", "B", "C", "D"):
            jobs[f"generator {arm} seed {seed}"] = F_GEN
    jobs["revision gate + headroom + PPO policy (seed 1)"] = rl_GF
    jobs["evaluation, 5 arms x 2 seeds + D schedules"] = 12 * eval_GF_arm
    jobs["profiling + overfit/learnability checks"] = 0.02 * F_GEN * 10
    total = sum(jobs.values())
    STEPS = 15_000                       # optimizer steps, equal for every generator arm; batch = videos / steps
    out["generator_runs"] = {k: dict(videos=int(v), steps=STEPS, batch=round(v / STEPS, 1)) for k, v in vids.items()}
    out["gpu_hours"] = {name: {"PFLOP": round(f / 1e6, 1), **{k: round(f / 1e3 / r / 3600, 2) for k, r in R_EFF.items()}}
                        for name, f in list(jobs.items()) + [("TOTAL", total)]}
    one_seed = total - 5 * F_GEN
    out["gpu_hours"]["TOTAL, one generator seed"] = {"PFLOP": round(one_seed / 1e6, 1),
                                                    **{k: round(one_seed / 1e3 / r / 3600, 2) for k, r in R_EFF.items()}}
    out["throughput_TFLOPs"] = R_EFF
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "budget.json"), "w") as f:
        json.dump(out, f, indent=1, default=lambda o: round(o, 3) if isinstance(o, float) else str(o))
    print(json.dumps(out, indent=1, default=lambda o: round(o, 2) if isinstance(o, float) else str(o)))


def pairs_single_causal_upto(levels):
    c = cum[levels - 1]
    return P_CTX * P_CTX + sum(N[k] * (P_CTX + cum[k]) for k in range(levels)), P_CTX + c


if __name__ == "__main__":
    main()
