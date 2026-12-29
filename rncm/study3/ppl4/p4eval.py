"""PPL-4 evaluation (PROTOCOL_PPL4.md §3): p3eval.py / eval_p2.py parts with identical code, sizes, contexts and keys,
for the three new cells (SGAS, SGSH, SGSS at seeds 40 / 41), plus the new part `postq`, which runs for every cell
including AH = PPL-3 LAT40SG.

- **Outputs:** new outputs go to runs/s3/ppl4/eval/<arm> and runs/s3/eval/P4_<arm>__dev3t. PPL-3 outputs of LAT40SG are
  read, never written.
- **Loading:** a P4 checkpoint is loaded into AOGenS with selvq.SelVQ installed (cell options from the arm spec). LAT40SG
  is loaded as before, then SelVQ is installed with (argmin, hard), which changes nothing it computes (test_p4 T1).
- **Posterior plan:** PS.posterior_plan is patched for cells only. argmin cells use the fp32 argmin (= before); sample
  cells use a keyed draw at KAPPA with catgen's evaluation keys and row-stable ids (as C0).
- **ctxdep VALID plans:** taken from this arm's own cond part (PPL-4 dir), as in PPL-3.
- **postq** (dev2 val contexts 0..1023 with their true futures; all keys fixed):
  - posterior statistics: H(q), max q, selected == argmin, distinct codes, the codebook's live codes;
  - prior vs posterior mismatch with every plan slot hidden: CE of the own posterior plan under the prior, KL(q || p),
    and the CE of the argmin plan.
usage: venv python rncm/study3/ppl4/p4eval.py gen --arm SGAS_s40 --parts std,cond,... --done DONE_primary
       venv python rncm/study3/ppl4/p4eval.py score --arm SGAS_s40 --done DONE_scoreXprimary
"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
if STAGE == "score" and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":       # eval3.py header (VM pickle crash)
    os.environ.pop("CUDA_VISIBLE_DEVICES")
import argparse, json, time  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4common as Q  # noqa: E402  (PPL-4 ledger; thread limits)
Q.set_threads()
import p3eval as P3E  # noqa: E402  (imports eval_p2 and its arm table; p3common routing re-pointed by p4common)
import selvq as SV  # noqa: E402
Q.redirect_outputs()
import numpy as np  # noqa: E402
import torch  # noqa: E402
EP, E3, PS, C = P3E.EP, P3E.E3, P3E.PS, Q.C
dev = EP.dev
N_S, V = EP.N_S, EP.V
assert C.ledger.PATH == Q.LEDGER_P4 and EP.P.RUNS == Q.RUNS

P4_ARMS = {}
for s in Q.SEEDS:
    for cell, (sel, tgt) in Q.CELLS.items():
        arm = Q.arm_name(cell, s)
        if cell == "AH":
            EP.ARMS[arm]["p4cell"] = (sel, tgt)            # PPL-3 LAT40SG (registered by p3eval)
        else:
            EP.ARMS[arm] = dict(kind="lat", gen=Q.GEN4(arm), seed=s, prior="joint", p4cell=(sel, tgt))
        P4_ARMS[arm] = (cell, sel, tgt)
_e3 = EP.e3name
EP.e3name = lambda arm: f"P4_{arm}" if arm in P4_ARMS and P4_ARMS[arm][0] != "AH" else _e3(arm)

_load = EP.load


def load(arm):
    spec = EP.ARMS[arm]
    if arm not in P4_ARMS:
        return _load(arm)
    sel, tgt = spec["p4cell"]
    tok = C.load_tok("A_ovr")
    gen = EP.LG.AOGenS("lat")
    SV.install(gen, sel, tgt, spec["seed"])
    sd = torch.load(spec["gen"], map_location="cpu")
    if "post.vq.n_fwd" not in sd:                       # LAT40SG (trained before SelVQ existed): counter not in the file
        sd["post.vq.n_fwd"] = torch.zeros((), dtype=torch.long)
    gen.load_state_dict(sd)
    gen = gen.to(dev).eval()
    return tok, gen, PS.joint_prior(gen)


EP.load = load
_pp = PS.posterior_plan


def posterior_plan(gen, ctx, codes, ids):
    if hasattr(gen, "p4_cell"):
        return SV.posterior_plan(gen, ctx, codes, ids)
    return _pp(gen, ctx, codes, ids)


PS.posterior_plan = posterior_plan
_p2p3 = P3E.ppl2_or_ppl3


def own_or_ppl23(arm, *sub):
    if arm in P4_ARMS and P4_ARMS[arm][0] != "AH":
        return os.path.join(EP.edir(arm), *sub)
    return _p2p3(arm, *sub)


P3E.ppl2_or_ppl3 = own_or_ppl23
_ctxuse = EP.part_ctxuse


def part_ctxuse(arm, tok, gen, prior_fn):
    """eval_p2.part_ctxuse, then (PPL-4 cells) the posterior entropy term of its context-only rate KL(q || p(.|c)) =
    CE - H(q): eval_p2 sets H = 0 for every non-categorical arm, which holds for argmin cells (deterministic posterior)
    but not for sample cells. Added as separate keys (*_p4); eval_p2's keys are kept as written."""
    _ctxuse(arm, tok, gen, prior_fn)
    if arm not in P4_ARMS:
        return
    p = os.path.join(EP.edir(arm), "ctxuse.json")
    res = json.load(open(p, encoding="utf-8"))
    if "posterior_entropy_nats_p4" in res:
        return
    sel = P4_ARMS[arm][1]
    fc = EP.futures(tok)["codes"].long().to(dev)
    _, ctx = C.encode(tok, C.dev2().frames[:E3.N_VAL])
    cx = ctx[:EP.N3].repeat_interleave(EP.K3, 0)
    ent, mx = [], []
    for i in range(0, EP.N3 * EP.K3, E3.BS):
        q, _ = SV.posterior_q(gen, cx[i:i + E3.BS], fc[i:i + E3.BS])
        ent.append((-(q * q.log()).sum(-1)).mean().item()); mx.append(q.max(-1).values.mean().item())
    res["q_entropy_nats_at_kappa_p4"] = float(np.mean(ent)); res["q_maxp_p4"] = float(np.mean(mx)); res["kappa_p4"] = SV.KAPPA
    res["posterior_entropy_nats_p4"] = res["q_entropy_nats_at_kappa_p4"] if sel == "sample" else 0.0
    res["context_only_rate_nats_p4"] = res["valid_tokens"]["random_m0"]["ce_correct"] - res["posterior_entropy_nats_p4"]
    json.dump(res, open(p, "w", encoding="utf-8"), indent=1)


EP.part_ctxuse = part_ctxuse
N_Q = 1024


@torch.no_grad()
def part_postq(arm, tok, gen, prior_fn):
    p = os.path.join(EP.edir(arm), "postq.pt")
    if os.path.exists(p):
        return
    t0 = time.time()
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:N_Q])
    ids = torch.arange(N_Q, device=dev)
    rows = {k: [] for k in ("H_q", "maxp", "sel_eq_argmin", "ce_prior_own", "kl_q_prior", "ce_prior_argmin")}
    own_all, nn_all = [], []
    allh = torch.ones(1, N_S, dtype=torch.bool, device=dev)
    for i in range(0, N_Q, 128):
        j = min(N_Q, i + 128)
        q, nn_ = SV.posterior_q(gen, ctx[i:j], true[i:j])
        k = posterior_plan(gen, ctx[i:j], true[i:j], ids[i:j])
        lp = prior_fn(ctx[i:j], k, allh.expand(j - i, -1)).float().log_softmax(-1)
        lpn = prior_fn(ctx[i:j], nn_, allh.expand(j - i, -1)).float().log_softmax(-1)
        rows["H_q"].append((-(q * q.log()).sum(-1)).mean(1).cpu())
        rows["maxp"].append(q.max(-1).values.mean(1).cpu())
        rows["sel_eq_argmin"].append((k == nn_).float().mean(1).cpu())
        rows["ce_prior_own"].append((-lp.gather(-1, k[..., None])[..., 0]).mean(1).cpu())
        rows["kl_q_prior"].append((q * (q.log() - lp)).sum(-1).mean(1).cpu())
        rows["ce_prior_argmin"].append((-lpn.gather(-1, nn_[..., None])[..., 0]).mean(1).cpu())
        own_all.append(k.cpu()); nn_all.append(nn_.cpu())
    out = {k: torch.cat(v) for k, v in rows.items()}
    own, nn_ = torch.cat(own_all), torch.cat(nn_all)
    cnt = torch.bincount(own.reshape(-1), minlength=V).float()
    pr = cnt / cnt.sum()
    summary = dict(cell=P4_ARMS[arm][1:], kappa=SV.KAPPA, n_contexts=N_Q,
                   distinct_codes_own=int((cnt > 0).sum()), distinct_codes_argmin=int(torch.unique(nn_).numel()),
                   pooled_entropy_own_nats=float(-(pr[pr > 0] * pr[pr > 0].log()).sum()),
                   codebook_live_ema=int((gen.post.vq.cs > 0.1).sum()),
                   **{f"mean_{k}": float(v.mean()) for k, v in out.items()}, sec=time.time() - t0)
    torch.save(dict(per_context=out, own=own.short(), argmin=nn_.short(), summary=summary), p)
    json.dump(summary, open(os.path.join(EP.edir(arm), "postq.json"), "w"), indent=1)
    E3.tick()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score"))
    ap.add_argument("--arm", required=True, choices=tuple(P4_ARMS))
    ap.add_argument("--parts", default="std")
    ap.add_argument("--done", default="")
    a = ap.parse_args([STAGE] + sys.argv[2:])
    if a.stage == "score":
        return EP.stage_score(a.arm, a.done or "DONE_score_extra")
    parts = a.parts.split(",")
    E3.JOB = C.ledger.Job(f"PPL4 eval {a.arm} {a.parts}", mem_gib=C.MEM_EVAL)
    tok, gen, prior_fn = EP.load(a.arm)
    print(f"PPL-4 eval {a.arm} cell {P4_ARMS[a.arm]} threads {Q.THREADS}", flush=True)
    for part in parts:
        t = time.time()
        if part == "postq":
            part_postq(a.arm, tok, gen, prior_fn)
        elif part == "ctxdep":
            P3E.part_ctxdep(a.arm, tok, gen, prior_fn)
        elif part == "std":
            EP.part_std(a.arm, tok, gen, prior_fn)
        elif part == "swap":
            EP.part_swap(a.arm, tok, gen)
        elif part == "cond":
            EP.part_cond(a.arm, tok, gen)
        elif part == "ctxuse":
            EP.part_ctxuse(a.arm, tok, gen, prior_fn)
        elif part == "prefixce":
            EP.part_prefix(a.arm, tok, gen, prior_fn, ce_only=True)
        elif part == "latency":
            EP.part_latency(a.arm, tok, gen, prior_fn)
        else:
            raise ValueError(f"part {part} not in PPL-4")
        print(a.arm, part, f"{time.time() - t:.0f}s", flush=True)
        E3.tick()
    if a.done:
        open(os.path.join(EP.edir(a.arm), a.done), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    E3.JOB.close()


if __name__ == "__main__":
    main()
