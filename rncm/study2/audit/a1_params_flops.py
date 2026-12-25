"""Study 2 audit A1 (CPU only): parameter counts and forward FLOPs per module for the study-1 tokenizers and generator.
FLOPs from torch.utils.flop_counter (matmul/conv only; 1 multiply-add = 2 FLOPs), batch 1, fp32 on CPU.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study2/audit/a1_params_flops.py"""
import os, sys, json, torch
from torch.utils.flop_counter import FlopCounterMode
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
import models as Mo

def n(m): return sum(p.numel() for p in m.parameters())
def flops(fn):
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad(): fn()
    return fc.get_total_flops()

torch.manual_seed(0)
out = {}
x = torch.rand(1, 10, 64, 64)
A = Mo.ResidualTok().eval()
Q = Mo.QueryTok().eval(); Q.vq_on.fill_(True); Q.vq.initialized.fill_(True)
out["A"] = dict(total=n(A), encoder=n(A.tok.enc), decoder_conv=n(A.tok.dec), quantizer_phi=n(A.tok.vq))
out["B"] = dict(total=n(Q), encoder=n(Q.enc), decoder_conv=n(Q.dec_conv),
                query_transformer=n(Q.qt) + n(Q.qn) + n(Q.feat) + n(Q.qinit) + Q.queries.numel() + n(Q.pos),
                code_maps=n(Q.to_c) + n(Q.from_c),
                decoder_transformer=n(Q.dt) + n(Q.dn) + n(Q.to_lat) + Q.pq.numel() + Q.tok_pos.numel() + Q.drop.numel())
cA = A.encode(x); cQ = Q.encode(x)
out["A"]["flops_encode"] = flops(lambda: A.encode(x)); out["A"]["flops_decode"] = flops(lambda: A.decode(cA))
out["B"]["flops_encode"] = flops(lambda: Q.encode(x)); out["B"]["flops_decode"] = flops(lambda: Q.decode(cQ))
out["B"]["flops_decode_upto2"] = flops(lambda: Q.decode(cQ, upto=2))
out["A"]["flops_decode_upto2"] = flops(lambda: A.decode(cA, upto=2))
out["B"]["flops_conv_encoder"] = flops(lambda: Q.enc(x)); out["B"]["flops_conv_decoder"] = flops(lambda: Q.dec_conv(torch.zeros(1, 64, 10, 8, 8)))
# training step proxy: forward of loss (backward ~ 2x forward)
A.train(); Q.train()
out["A"]["flops_train_forward"] = flops(lambda: A.loss(x)); out["B"]["flops_train_forward"] = flops(lambda: Q.loss(x))
G = Mo.AOGen().eval()
ctx = torch.zeros(1, 64, 5, 8, 8); codes = torch.zeros(1, Mo.N_TOK, dtype=torch.long); mask = torch.ones(1, Mo.N_TOK, dtype=torch.bool)
out["gen"] = dict(total=n(G), flops_per_pass=flops(lambda: G(ctx, codes, mask)), seq_len=320 + Mo.N_TOK,
                  note="every pass runs the full 660-token sequence whatever the mask; a budget-84 generation runs 6 such passes, fwd1 4, fwd2 8")
# what a truncated sequence (context + 84 tokens) would cost, using a generator of the same width/depth
import common
T = common.Transformer(320, 8, 8)
out["gen"]["flops_per_pass_if_truncated_to_84"] = flops(lambda: T(torch.zeros(1, 320 + 84, 320)))
out["gen"]["flops_per_pass_full_transformer_only"] = flops(lambda: T(torch.zeros(1, 660, 320)))
for k in ("A", "B"):
    for kk, v in list(out[k].items()):
        if kk.startswith("flops"): out[k][kk + "_G"] = round(v / 1e9, 3)
out["gen"]["flops_per_pass_G"] = round(out["gen"]["flops_per_pass"] / 1e9, 3)
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a1_params_flops.json"), "w"), indent=1)
