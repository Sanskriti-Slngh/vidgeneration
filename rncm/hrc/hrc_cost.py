"""Training and inference compute of HRC vs G-FLAT, counted on CPU with torch.utils.flop_counter (no GPU, no training):
  - parameters (generator used at inference, training-only encoder, total)
  - FLOPs of one training step (forward + backward) at batch B for HRC (hrc_loss.step_loss: one M forward of 684 tokens per
    row + E) and for G-FLAT (train_gen3 --arm flat step: one AOGen forward of 660 tokens per row), same inputs
  - FLOPs per generated sample (8 passes each) for HRC and G-FLAT, same counter (G-FLAT checked against Stage 0's value)
  - the number of steps a compute-matched baseline needs: 7,500 x ratio (PROTOCOL_HRC.md §5)
FLOP counts are batch-linear, so B = 4 on CPU gives the per-row ratio. -> results/hrc/cost_cpu.json"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import hrc_model as HM, hrc_loss as HL, hrc_sample as HS  # noqa: E402

B = 4
STAGE0_GFLAT_GFLOPS_PER_SAMPLE = 141.4397952        # results/s3/stage0/stage0_analysis.json (BASE arm, 8 passes)


_SDPA = F.scaled_dot_product_attention


def _sdpa_math(q, k, v, attn_mask=None, **kw):
    """explicit attention (same result): CPU FlopCounterMode does not count the fused kernel (measured: 0 FLOPs)."""
    a = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if attn_mask is not None:
        a = a.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else a + attn_mask
    return a.softmax(-1) @ v


def flops(fn):
    F.scaled_dot_product_attention = _sdpa_math
    try:
        with FlopCounterMode(display=False) as fc:
            fn()
    finally:
        F.scaled_dot_product_attention = _SDPA
    return fc.get_total_flops()


def main():
    torch.manual_seed(0)
    ctx = torch.randn(B, 64, 5, 8, 8)
    codes = torch.randint(0, Mo.VOCAB, (B, Mo.N_TOK))
    hrc = HM.HRCGen().train()
    gflat = Mo.AOGen().train()

    def step_hrc():
        loss, _ = HL.step_loss(hrc, ctx, codes)
        loss.backward()

    def step_gflat():
        mask = LG.flat_masks(B, ctx.device)
        lg = gflat(ctx, Mo.corrupt(codes, mask), mask)
        F.cross_entropy(lg[mask].float(), codes[mask]).backward()

    def enc_only():
        mem, csum = hrc.post.memory(ctx, codes)
        l1 = hrc.post.logits1(mem, csum)
        hrc.post.logits2(mem, csum, F.one_hot(l1.argmax(-1), HM.C1).float())
    fh, fg = flops(step_hrc), flops(step_gflat)
    with torch.no_grad():
        fe = flops(enc_only)
        hrc.eval()
        fi = flops(lambda: HS.sample(hrc, ctx, torch.arange(B), 41_001, 41_501)) / B
        import s3sampler as SS
        gflat.eval()
        fgi = flops(lambda: SS.sample(gflat, "flat", ctx, torch.arange(B), 41_001, 41_501)) / B
    ratio = fh / fg
    res = dict(params=HM.param_report(hrc), gflat_params_M=round(HM.n_params(gflat) / 1e6, 4),
               train_step_gflops_per_row=dict(hrc=fh / B / 1e9, gflat=fg / B / 1e9, encoder_forward=fe / B / 1e9),
               train_flop_ratio_hrc_over_gflat=ratio,
               compute_matched_baseline_steps=round(7500 * ratio), compute_matched_baseline_videos=round(240_000 * ratio),
               infer_gflops_per_sample=dict(hrc=fi / 1e9, gflat=fgi / 1e9, gflat_stage0_gpu_counter=STAGE0_GFLAT_GFLOPS_PER_SAMPLE),
               infer_flop_ratio_hrc_over_gflat=fi / fgi,
               passes_per_sample=dict(hrc=len(HS.Z1_COUNTS) + len(HS.Z2_COUNTS) + len(HS.V_COUNTS), gflat=8),
               note="FlopCounterMode counts matmul / attention FLOPs (fp32 CPU); per-row values are batch-independent. "
                    "Attention counted through an explicit matmul implementation (the CPU counter skips the fused kernel). "
                    "G-FLAT's CPU count is checked against Stage 0's GPU count (17.68 GFLOPs per pass).")
    json.dump(res, open(os.path.join(H.RES, "cost_cpu.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
