"""CD0 / CD1 GPU-acceleration assessment (user request, 2027-01-01). A SMALL benchmark, not a CD0 run: 16 dev2
evaluation contexts (ids 512..527), the D1 DENSE_s40 model, identical inputs on CPU and GPU, every CD0 stage compared
output by output (codes, z*, prior samples, the dependence map I, its top-k graphs, RM-CE, pre-pass states), plus
throughput and peak memory, extrapolated to the full CD0 workload. The GPU part is a ledger Job in the HRC ledger.
The CD1 part times a representative toy training step (tiny gated transformer) on both devices.
-> results/hrc/cd_design/gpu_bench.json"""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE, hrc_sd_precheck as D0  # noqa: E402
import cd_common as CC  # noqa: E402

C = H.C
# the authoritative HRC ledger is the MAIN checkout's (the D1 jobs are booked there); the worktree holds a stale copy
C.ledger.PATH = "I:/tiyavideoproj/vidgeneration/rncm/results/hrc/gpu_ledger.json"
OUT = os.path.join(H.RES, "cd_design", "gpu_bench.json")
IDS = list(range(512, 528))
KEY1 = 85_001
KS = (55, 110)

# full CD0 workload in plan-pass ROWS (one row = one context through one plan pass), per seed; from the matrix §2
# rank set 256 contexts: 2 prior samples (4 passes each) + 2 leak-free maps (25 each) + 1 pre-pass
# eval set 256 contexts: the same + the leaky map at z* (25) + RM-CE: 8 masks x (DENSE, EMPTY + 7 graphs x 2 rho)
# counterfactual pairs: 64 bases x 4 variants = 256 contexts x (2 samples + 2 maps + 1 pre-pass)
N_GRAPHS = 2 + 7 * 2
WORK = dict(rank=256 * (2 * 4 + 2 * 25 + 1), eval=256 * (2 * 4 + 2 * 25 + 25 + 1 + 8 * N_GRAPHS),
            counterfactual=256 * (2 * 4 + 2 * 25 + 1))
ROWS_PER_SEED = sum(WORK.values())
N_ENCODE = 512 + 256                                        # dev2 256..767 + the counterfactual contexts (seed-free)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, dev, reps=1):
    sync(dev); t = time.time()
    for _ in range(reps):
        r = fn()
    sync(dev)
    return r, (time.time() - t) / reps


def topk_sets(I, k):
    G = CC.topk_graph(I.cpu().numpy(), k)
    return G.reshape(len(G), -1) > 0


@torch.no_grad()
def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    assert torch.cuda.is_available()
    cpu, gpu = torch.device("cpu"), torch.device("cuda")
    ev = C.dev2()
    frames = ev.frames[IDS]
    ids = torch.tensor(IDS)
    path = os.path.join(DD.ROOT, "gen_DENSE_s40", "gen.pt")
    masks = D0.pm_masks_for(IDS)
    R = dict(ids=IDS, model="gen_DENSE_s40", threads=torch.get_num_threads(), workload_rows_per_seed=WORK,
             rows_per_seed=ROWS_PER_SEED, note="fp32 plan passes on both devices (autocast off; Turing: no TF32)")

    # ------------------------------------------------------------------ CPU reference
    tok_c = C.load_tok("A_ovr", dev="cpu")
    (codes_c, ctx_c), t_enc_c = timed(lambda: C.encode(tok_c, frames, bs=16, dev="cpu"), cpu)
    m_c = SE.load_sd(path, "cpu")
    zs_c, t_zs_c = timed(lambda: CC.zstar(m_c, ctx_c, codes_c), cpu)
    zp_c, t_sp_c = timed(lambda: CC.sample_prior(m_c, ctx_c, ids, KEY1), cpu)
    I_c, t_I_c = timed(lambda: CC.fast_dep_info(m_c, ctx_c, zp_c), cpu)
    Il_c, _ = timed(lambda: CC.fast_dep_info(m_c, ctx_c, zs_c), cpu)
    G110 = torch.as_tensor(CC.topk_graph(I_c.numpy(), 110))
    g_sets = dict(dense=CC.dense_rows(len(IDS), cpu), empty=torch.zeros(len(IDS), SD.S, SD.S), oracle110=G110)
    rm_c, t_rm = {}, 0.0
    for k, g in g_sets.items():
        r, t = timed(lambda: CC.rmce_rows(m_c, ctx_c, zs_c, masks, g), cpu); rm_c[k] = r; t_rm += t
    pp_c, _ = timed(lambda: CC.prepass_states(m_c, ctx_c), cpu)
    # CPU plan-pass throughput at the thread count used (rows / s)
    zb = zp_c.repeat(7, 1)[:100]; cb = ctx_c.repeat(7, 1, 1, 1, 1)[:100]; hb = torch.ones(100, SD.S, dtype=torch.bool)
    _, t100 = timed(lambda: CC.plan_forward_split(m_c, cb, zb, hb, hb, CC.dense_rows(100, cpu)), cpu, reps=2)
    cpu_rows_s = 100 / t100
    R["cpu"] = dict(encode_s_per_ctx=t_enc_c / len(IDS), zstar_s=t_zs_c, sample_prior_s=t_sp_c,
                    fast_dep_info_s_per_ctx=t_I_c / len(IDS), rmce_s_per_ctx_per_graph=t_rm / len(IDS) / len(g_sets),
                    plan_rows_per_s=cpu_rows_s)

    # ------------------------------------------------------------------ GPU (ledger job)
    assert os.path.samefile(C.ledger.PATH, "I:/tiyavideoproj/vidgeneration/rncm/results/hrc/gpu_ledger.json")
    job = C.ledger.Job("cd_gpu_bench (CD0/CD1 GPU-acceleration benchmark, 16 contexts)", mem_gib=8.0)
    try:
        torch.cuda.reset_peak_memory_stats()
        tok_g = C.load_tok("A_ovr", dev="cuda")
        C.encode(tok_g, frames[:2], bs=16, dev="cuda")                                   # warm-up
        (codes_g, ctx_g), t_enc_g = timed(lambda: C.encode(tok_g, frames, bs=16, dev="cuda"), gpu)
        m_g = SE.load_sd(path, "cuda")
        CC.plan_lp(m_g, ctx_c[:2].cuda(), zp_c[:2].cuda(), torch.ones(2, SD.S, dtype=torch.bool, device=gpu),
                   CC.dense_rows(2, gpu))                                                   # warm-up
        cg, kg = ctx_c.cuda(), codes_c.cuda()
        zs_g, t_zs_g = timed(lambda: CC.zstar(m_g, cg, kg), gpu)
        zp_g, t_sp_g = timed(lambda: CC.sample_prior(m_g, cg, ids, KEY1), gpu)
        I_g, t_I_g = timed(lambda: CC.fast_dep_info(m_g, cg, zp_c.cuda()), gpu)          # identical z
        Il_g, _ = timed(lambda: CC.fast_dep_info(m_g, cg, zs_c.cuda()), gpu)
        rm_g = {k: CC.rmce_rows(m_g, cg, zs_c.cuda(), masks.cuda(), g.cuda()).cpu() for k, g in g_sets.items()}
        pp_g = CC.prepass_states(m_g, cg).cpu()
        # end-to-end GPU pipeline (GPU encoding in the fp16 autocast D1 used, GPU z*, GPU sample, GPU map)
        zs_e = CC.zstar(m_g, ctx_g, codes_g)
        zp_e = CC.sample_prior(m_g, ctx_g, ids, KEY1)
        I_e = CC.fast_dep_info(m_g, ctx_g, zp_e).cpu()
        # throughput vs rows per forward
        thr = {}
        for rows in (100, 400, 800, 1600, 3200):
            rep = (rows + len(IDS) - 1) // len(IDS)
            zb = zp_c.cuda().repeat(rep, 1)[:rows]; cb = cg.repeat(rep, 1, 1, 1, 1)[:rows]
            hb = torch.ones(rows, SD.S, dtype=torch.bool, device=gpu)
            torch.cuda.reset_peak_memory_stats()
            try:
                _, t = timed(lambda: CC.plan_forward_split(m_g, cb, zb, hb, hb, CC.dense_rows(rows, gpu)), gpu, reps=3)
                thr[rows] = dict(rows_per_s=rows / t, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            except Exception as e:                                                     # noqa: BLE001
                thr[rows] = dict(error=repr(e)[:300]); torch.cuda.empty_cache()
            del zb, cb, hb
        peak_total = torch.cuda.max_memory_allocated() / 2 ** 30
        R["gpu"] = dict(encode_s_per_ctx=t_enc_g / len(IDS), zstar_s=t_zs_g, sample_prior_s=t_sp_g,
                        fast_dep_info_s_per_ctx=t_I_g / len(IDS), throughput=thr)
        R["cd1_toy_step"] = toy_bench(cpu, gpu)
    finally:
        job.close()
    R["gpu_bench_hours"] = round((time.time() - job.t0) / 3600, 4)

    # ------------------------------------------------------------------ agreement
    off = SD.OFFDIAG
    def map_cmp(A, B):
        A, B = A.cpu(), B.cpu()
        d = (A - B)[:, off].abs()
        o = dict(max_abs=float(d.max()), max_rel=float((d / A[:, off].abs().clamp_min(1e-3)).max()))
        for k in KS:
            a, b = topk_sets(A, k), topk_sets(B, k)
            o[f"top{k}_identical_contexts"] = int((a == b).all(1).sum())
            o[f"top{k}_min_jaccard"] = float(((a & b).sum(1) / (a | b).sum(1)).min())
            ga = CC.topk_graph(np.nanmean(A.numpy(), 0)[None], k)[0] > 0
            gb = CC.topk_graph(np.nanmean(B.numpy(), 0)[None], k)[0] > 0
            o[f"global_top{k}_identical"] = bool((ga == gb).all())
        return o
    R["agreement"] = dict(
        encode_codes_equal=float((codes_c == codes_g.cpu()).float().mean()),
        encode_ctx_max_abs=float((ctx_c - ctx_g.cpu()).abs().max()),
        encode_ctx_rel_rms=float((ctx_c - ctx_g.cpu()).pow(2).mean().sqrt() / ctx_c.pow(2).mean().sqrt()),
        zstar_slot_agree=float((zs_c == zs_g.cpu()).float().mean()),
        zprior_slot_agree=float((zp_c == zp_g.cpu()).float().mean()),
        I_leakfree_same_z=map_cmp(I_c, I_g), I_leaky_same_z=map_cmp(Il_c, Il_g),
        rmce_max_abs={k: float((rm_c[k] - rm_g[k]).abs().max()) for k in g_sets},
        rmce_mean_cpu={k: float(rm_c[k].mean()) for k in g_sets}, rmce_mean_gpu={k: float(rm_g[k].mean()) for k in g_sets},
        prepass_max_abs=float((pp_c - pp_g).abs().max()),
        end_to_end=dict(zstar_slot_agree=float((zs_c == zs_e.cpu()).float().mean()),
                        zprior_slot_agree=float((zp_c == zp_e.cpu()).float().mean()),
                        I=map_cmp(I_c, I_e)))

    # ------------------------------------------------------------------ extrapolation
    json.dump(R, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)
    best = max((v for v in R["gpu"]["throughput"].values() if "rows_per_s" in v), key=lambda v: v["rows_per_s"])
    R["extrapolation"] = dict(
        rows_total=2 * ROWS_PER_SEED,
        cpu_one_process_h=2 * ROWS_PER_SEED / cpu_rows_s / 3600 + N_ENCODE * R["cpu"]["encode_s_per_ctx"] / 3600,
        gpu_h=2 * ROWS_PER_SEED / best["rows_per_s"] / 3600 + N_ENCODE * R["gpu"]["encode_s_per_ctx"] / 3600,
        gpu_peak_gib=best["peak_gib"])
    json.dump(R, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(R, indent=1))


class ToyGated(nn.Module):
    """the size class CD1 needs: 12 latent slots, 4 context tokens, D 64, 2 layers, gated attention."""
    def __init__(self, S=12, V=8, D=64, L=2):
        super().__init__()
        self.S, self.V = S, V
        self.emb = nn.Embedding(V + 1, D); self.pos = nn.Parameter(torch.randn(S + 4, D) * 0.02)
        self.ctx = nn.Linear(8, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(D, 4, 4 * D, batch_first=True, dropout=0.0) for _ in range(L)])
        self.gate = nn.Sequential(nn.Linear(8, D), nn.Tanh(), nn.Linear(D, S * S))
        self.head = nn.Linear(D, V)

    def forward(self, c, z, hid):
        g = torch.sigmoid(self.gate(c)).view(-1, self.S, self.S)
        top = g.flatten(1).topk(self.S * 3, -1).indices
        hard = torch.zeros_like(g.flatten(1)).scatter_(1, top, 1.0).view_as(g)
        gs = hard + g - g.detach()
        bias = torch.zeros(len(c), self.S + 4, self.S + 4, device=c.device)
        bias[:, 4:, 4:] = torch.log(gs.transpose(1, 2).clamp_min(1e-6))
        x = torch.cat([self.ctx(c).view(-1, 1, 64).expand(-1, 4, -1), self.emb(torch.where(hid, self.V, z))], 1) + self.pos
        for lyr in self.layers:
            x = lyr(x, src_mask=bias.repeat_interleave(4, 0))
        return self.head(x[:, 4:])


@torch.enable_grad()
def toy_bench(cpu, gpu, B=512, steps=30):
    out = {}
    for dev in (cpu, gpu):
        torch.manual_seed(0)
        m = ToyGated().to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3)
        c = torch.randn(B, 8, device=dev); z = torch.randint(0, 8, (B, 12), device=dev)
        hid = torch.rand(B, 12, device=dev) < 0.5

        def step():
            loss = nn.functional.cross_entropy(m(c, z, hid)[hid], z[hid])
            opt.zero_grad(); loss.backward(); opt.step()
        step(); step()
        _, t = timed(step, dev, reps=steps)
        out[dev.type] = dict(s_per_step=t, steps_per_s=1 / t, batch=B)
    out["speedup"] = out["cpu"]["s_per_step"] / out["cuda"]["s_per_step"]
    return out


if __name__ == "__main__":
    main()
