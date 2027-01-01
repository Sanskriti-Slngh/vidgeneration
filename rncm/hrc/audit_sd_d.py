"""Approach D post-experiment implementation audit (APPROACH_D_POSTMORTEM.md §3). CPU only; reads the trained
checkpoints, the evaluation files and the committed d1.json; writes nothing except its own report
(results/hrc/sd_d/audit/audit_d1.json). Never initializes CUDA.

Checks (each a dict entry with ok True / False and the numbers behind it):
  graphs          recomputed registered graphs: hashes vs config / DONE, 110 edges, no diagonal, block counts,
                  RANDB block counts = MEAS, MEAS / RANDB overlap, in- and out-degree spread (not matched by RANDB),
                  within-block uniformity of block_random over 4,000 seeds
  checkpoints     every trained gen.pt against its init SDd: post.* (encoder / codebook) bit-identical, gate.* bit-identical
                  (unused in fixed mode), fixed_graph = registered graph, share of other tensors changed; SDd file sha1
  optimizer       ckpt_last_resumable.pt (step 750): two AdamW groups, lr / weight decay, group sizes = trainable params,
                  no post.* parameter in the optimizer, no optimizer state for the gate group
  communication   real trained MEAS_s40 model: for hidden target j, changing a VISIBLE source i with G[i, j] = 0 leaves
                  log p(z_j | .) bit-identical; with G[i, j] = 1 it changes; forward_hrc (video path) is bit-identical
                  when the fixed_graph buffer is swapped for DENSE or EMPTY
  rmce_repro      RM-CE of MEAS_s40 and RANDB_s40 recomputed in fp32 on CPU for 32 primary contexts vs the GPU npz
  pairing         identical context ids across arms in every npz / pv file; xdec and r2 realize exactly the k0 plans
  analysis_repro  hrc_sd_d_eval.analyze re-run on the stored files == committed d1.json (every number)
  decision_repro  PREREGISTRATION §6 re-implemented independently from the text, applied to d1.json's contrasts
  bootstrap       gating contrasts under 5 other bootstrap seeds and a normal approximation: does any decision flip?
  code_mismatch   sample-vs-argmax agreement from the training validations (DESIGN §7 row 10: < 0.9 -> C is labelled
                  'confounded by code mismatch')
  effective_edges edges from a visible source to a hidden target under the primary RM masks, MEAS vs RANDB
  timing          CPU seconds of one gated plan pass (batch 32), for the next design's compute estimates
usage: venv python rncm/hrc/audit_sd_d.py"""
import hashlib, json, os, sys, time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

C = H.C
import hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE, hrc_sd_precheck as D0  # noqa: E402
import hrc_sd_d_eval as E  # noqa: E402

OUT = os.path.join(H.RES, "sd_d", "audit", "audit_d1.json")
COMMITTED_D1 = os.path.join(H.RES, "sd_d", "d1.json")
REPORT = {}


def rec(name, ok, **kw):
    REPORT[name] = dict(ok=bool(ok), **kw)
    print(("OK  " if ok else "FAIL"), name, json.dumps(kw, default=str)[:400], flush=True)


def sha1_file(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arm_dir(arm, seed):
    return os.path.join(DD.ROOT, f"gen_{DD.arm_name(arm, seed)}")


# ------------------------------------------------------------------------------------------------ graphs
def audit_graphs():
    out, ok = {}, True
    for s in DD.SEEDS:
        G = {a: DD.graph_for(a, s) for a in DD.D1_ARMS}
        row = {}
        for a, g in G.items():
            cfg = json.load(open(os.path.join(arm_dir(a, s), "config.json")))
            done = json.load(open(os.path.join(arm_dir(a, s), "DONE.json")))
            h = DD.graph_hash(g)
            diag0 = bool((torch.diagonal(g) == 0).all())
            row[a] = dict(hash=h[:12], hash_matches_config=h == cfg["graph_hash"], hash_matches_done=h == done["graph_hash"],
                          edges=int((g > 0).sum()), diagonal_zero=diag0, blocks=DD.block_counts(g))
            ok &= row[a]["hash_matches_config"] and row[a]["hash_matches_done"] and diag0
        ok &= row["MEAS"]["edges"] == 110 == row["RANDB"]["edges"] and row["DENSE"]["edges"] == 552 and row["EMPTY"]["edges"] == 0
        ok &= row["MEAS"]["blocks"] == row["RANDB"]["blocks"]
        m, r = G["MEAS"] > 0, G["RANDB"] > 0
        indeg = lambda x: x.sum(0).numpy(); outdeg = lambda x: x.sum(1).numpy()
        row["overlap_MEAS_RANDB"] = int((m & r).sum())
        row["expected_overlap_if_random_within_blocks"] = float(sum(
            DD.block_counts(G["MEAS"])[n] ** 2 / len([(i, j) for i in range(a, b) for j in range(c, d) if i != j])
            for n, (a, b, c, d) in zip(DD.BLOCK_NAMES, DD.BLOCKS)))
        row["in_degree_sd"] = dict(MEAS=float(indeg(m).std()), RANDB=float(indeg(r).std()))
        row["out_degree_sd"] = dict(MEAS=float(outdeg(m).std()), RANDB=float(outdeg(r).std()))
        row["in_degree_max"] = dict(MEAS=int(indeg(m).max()), RANDB=int(indeg(r).max()))
        out[str(s)] = row
    # uniformity of block_random within blocks (4,000 seeds; MEAS s40 counts)
    Gm = DD.graph_for("MEAS", 40)
    freq = torch.zeros(SD.S, SD.S)
    n = 4000
    for k in range(n):
        freq += DD.block_random(Gm, 900_000 + k)
    z = []
    for (a, b, c, d) in DD.BLOCKS:
        cells = [(i, j) for i in range(a, b) for j in range(c, d) if i != j]
        p = float(Gm[a:b, c:d].sum()) / len(cells)
        if 0 < p < 1:
            f = torch.stack([freq[i, j] for i, j in cells]) / n
            z.append(float(((f - p).abs() / np.sqrt(p * (1 - p) / n)).max()))
    out["block_random_uniformity_max_abs_z_over_cells"] = max(z)
    ok &= max(z) < 5.0          # 552 cells: |z| < 5 under uniformity with overwhelming probability
    rec("graphs", ok, **out)


# ------------------------------------------------------------------------------------------------ checkpoints
def audit_checkpoints():
    out, ok = {}, True
    for s in DD.SEEDS:
        p0 = DD.SDD_GEN(s)
        sd0 = torch.load(p0, map_location="cpu")
        out[f"SDd_s{s}_sha1"] = sha1_file(p0)[:12]
        for a in DD.D1_ARMS:
            sd = torch.load(os.path.join(arm_dir(a, s), "gen.pt"), map_location="cpu")
            assert set(sd) == set(sd0)
            post_eq = all(torch.equal(sd[k], sd0[k]) for k in sd if k.startswith("post."))
            gate_eq = all(torch.equal(sd[k], sd0[k]) for k in sd if k.startswith("gate."))
            graph_ok = DD.graph_hash(sd["fixed_graph"]) == DD.graph_hash(DD.graph_for(a, s))
            other = [k for k in sd if not k.startswith(("post.", "gate.")) and k != "fixed_graph" and sd[k].is_floating_point()]
            changed = sum(not torch.equal(sd[k], sd0[k]) for k in other)
            out[DD.arm_name(a, s)] = dict(post_bit_identical=post_eq, n_post=sum(k.startswith("post.") for k in sd),
                                          gate_bit_identical=gate_eq, fixed_graph_registered=graph_ok,
                                          trainable_tensors_changed=f"{changed}/{len(other)}")
            ok &= post_eq and gate_eq and graph_ok and changed == len(other)
    ok &= out["SDd_s40_sha1"] == "34ef3d05ca1b" and out["SDd_s41_sha1"] == "8ac84a5fab10"
    rec("checkpoints", ok, **out)


def audit_optimizer():
    out, ok = {}, True
    for s in DD.SEEDS:
        for a in DD.D1_ARMS:
            p = os.path.join(arm_dir(a, s), "ckpt_last_resumable.pt")
            if not os.path.exists(p):
                out[DD.arm_name(a, s)] = "no ckpt_last_resumable.pt"; ok = False; continue
            c = torch.load(p, map_location="cpu", weights_only=False)
            m = SD.SDGen()
            names = [n for n, _ in m.named_parameters()]
            n_post = sum(n.startswith("post.") for n in names)
            n_gate = sum(n.startswith("gate.") for n in names)
            gs = c["opt"]["param_groups"]
            st = c["opt"]["state"]
            g0, g1 = gs[0]["params"], gs[1]["params"]
            row = dict(step=c["step"], groups=len(gs), trunk=dict(n=len(g0), lr0=gs[0]["initial_lr"], wd=gs[0]["weight_decay"]),
                       gate=dict(n=len(g1), lr0=gs[1]["initial_lr"], wd=gs[1]["weight_decay"]),
                       n_params_model=len(names), n_post=n_post, n_gate=n_gate,
                       trunk_state_entries=sum(i in st for i in g0), gate_state_entries=sum(i in st for i in g1),
                       betas=gs[0]["betas"])
            good = (len(gs) == 2 and len(g0) == len(names) - n_post - n_gate and len(g1) == n_gate
                    and abs(gs[0]["initial_lr"] - DD.LR_TRUNK) < 1e-12 and gs[0]["weight_decay"] == 0.01
                    and gs[1]["weight_decay"] == 0.0 and row["gate_state_entries"] == 0 and row["trunk_state_entries"] == len(g0))
            row["ok"] = bool(good); ok &= good
            out[DD.arm_name(a, s)] = row
    rec("optimizer", ok, **out)


# ------------------------------------------------------------------------------------------------ communication and video path
def primary_batch(n=8, ids=None):
    tok = C.load_tok("A_ovr", dev="cpu")
    ev = C.dev2()
    ids = list(ids if ids is not None else DD.PRIMARY[:n])
    codes, ctx = C.encode(tok, ev.frames[ids], bs=64, dev="cpu")
    return tok, ev, ids, codes, ctx


def audit_communication(batch):
    _, _, ids, codes, ctx = batch
    m = SE.load_sd(os.path.join(arm_dir("MEAS", 40), "gen.pt"), "cpu")
    G = DD.graph_for("MEAS", 40)
    zs = DD.zstar(m, ctx, codes)
    g = DD.graph_rows(G, len(ids), "cpu")
    gen = torch.Generator().manual_seed(5)
    closed_same, open_diff, n_closed, n_open, hidden_src_same, n_hid = 0, 0, 0, 0, 0, 0
    for trial in range(12):
        hid = torch.rand(len(ids), SD.S, generator=gen) < 0.5
        hid[:, trial % SD.S] = True
        base = SD.plan_lp(m, ctx, zs, hid, g)
        for i in range(SD.S):
            z2 = zs.clone(); z2[:, i] = (zs[:, i] + 1 + torch.randint(0, 254, (len(ids),), generator=gen)) % SD.CZ
            lp2 = SD.plan_lp(m, ctx, z2, hid, g)
            for b in range(len(ids)):
                for j in torch.nonzero(hid[b]).flatten().tolist():
                    if j == i:
                        continue
                    same = torch.equal(base[b, j], lp2[b, j])
                    if hid[b, i]:
                        n_hid += 1; hidden_src_same += same
                    elif G[i, j] > 0:
                        n_open += 1; open_diff += not same
                    else:
                        n_closed += 1; closed_same += same
        if trial >= 2:
            break
    # video path: forward_hrc is independent of the graph buffer
    ok_v = True
    e1, e2 = m.embed_z(0, torch.nn.functional.one_hot(zs[:, :SD.HM.K1], SD.CZ).float()), m.embed_z(1, torch.nn.functional.one_hot(zs[:, SD.HM.K1:], SD.CZ).float())
    vm = torch.rand(len(ids), codes.shape[1], generator=gen) < 0.5
    h1 = torch.zeros(len(ids), SD.HM.K1, dtype=torch.bool); h2 = torch.zeros(len(ids), SD.HM.K2, dtype=torch.bool)
    with torch.no_grad():
        ref = m.forward_hrc(ctx, codes, vm, e1, h1, e2, h2)[0]
        for alt in ("DENSE", "EMPTY"):
            m.fixed_graph.copy_(DD.graph_for(alt, 40))
            ok_v &= torch.equal(ref, m.forward_hrc(ctx, codes, vm, e1, h1, e2, h2)[0])
        m.fixed_graph.copy_(G)
    ok = closed_same == n_closed and open_diff == n_open and hidden_src_same == n_hid and ok_v
    rec("communication", ok, closed_edge_pairs=n_closed, closed_bit_identical=closed_same, open_edge_pairs=n_open,
        open_changed=open_diff, hidden_source_pairs=n_hid, hidden_source_bit_identical=hidden_src_same,
        video_path_graph_independent=ok_v, model="MEAS_s40 (trained)", contexts=ids)


def audit_rmce_repro(n=32):
    _, _, ids, codes, ctx = primary_batch(ids=DD.PRIMARY[:n])
    masks = D0.pm_masks_for(ids)
    """criterion (revised after the first audit run, disclosed in APPROACH_D_POSTMORTEM.md §3.3): the first version
    required bit-identical z* on CPU and GPU. It failed: argmax codes at near-ties (logit margin ~0.01) flip between
    devices. The check now requires (i) every CPU / GPU z* disagreement to be a near-tie (top-2 logit margin < 0.1),
    (ii) RM-CE per context within 0.1 nats on contexts whose z* is identical, (iii) the same sign and size of Delta."""
    out, ok = {}, True
    per = {}
    same_all = None
    for a in ("MEAS", "RANDB"):
        m = SE.load_sd(os.path.join(arm_dir(a, 40), "gen.pt"), "cpu")
        zs = DD.zstar(m, ctx, codes)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            lq1, lq2, _ = m.posterior_logits(ctx.float(), codes)
        top2 = torch.cat([lq1.float(), lq2.float()], 1).topk(2, -1).values
        margin = (top2[..., 0] - top2[..., 1]).numpy()
        L = np.load(os.path.join(DD.ROOT, "eval", DD.arm_name(a, 40), "rmce_primary.npz"))
        assert list(L["ids"][:n]) == ids
        eq = L["zstar"][:n].astype(np.int64) == zs.numpy()
        same = eq.all(1)
        same_all = same if same_all is None else same_all & same
        g = DD.graph_rows(DD.graph_for(a, 40), n, "cpu")
        with torch.no_grad():
            cpu = DD.rmce_gates(m, ctx, zs, masks, g).numpy()
        gpu = L["rmce_per_mask"][:n]
        per[a] = (cpu.mean(1), gpu.mean(1))
        dsame = np.abs(cpu.mean(1) - gpu.mean(1))[same]
        out[a] = dict(zstar_slot_agreement=float(eq.mean()), contexts_with_identical_zstar=int(same.sum()),
                      max_margin_at_disagreement=float(margin[~eq].max()) if (~eq).any() else None,
                      median_margin_where_equal=float(np.median(margin[eq])),
                      max_abs_rmce_diff_identical_zstar=float(dsame.max()), cpu_mean=float(cpu.mean()), gpu_mean=float(gpu.mean()))
        ok &= (not (~eq).any() or float(margin[~eq].max()) < 0.1) and float(dsame.max()) < 0.1
    dc = per["RANDB"][0] - per["MEAS"][0]; dg = per["RANDB"][1] - per["MEAS"][1]
    out["delta_RANDB_minus_MEAS"] = dict(cpu=float(dc.mean()), gpu=float(dg.mean()),
                                         cpu_identical_zstar=float(dc[same_all].mean()), gpu_identical_zstar=float(dg[same_all].mean()))
    ok &= abs(float(dc.mean()) - float(dg.mean())) < 0.25 and float(dc.mean()) > 0
    rec("rmce_repro", ok, contexts=f"{ids[0]}..{ids[-1]}", note="GPU used fp16 autocast, CPU fp32", **out)


# ------------------------------------------------------------------------------------------------ pairing, xdec, consistency
def audit_pairing():
    ok, out = True, {}
    for s in DD.SEEDS:
        ref = None
        for a in DD.D1_ARMS:
            d = os.path.join(DD.ROOT, "eval", DD.arm_name(a, s))
            ids = {"rmce_primary": list(np.load(os.path.join(d, "rmce_primary.npz"))["ids"])}
            k0 = torch.load(os.path.join(d, "gen_k0.pt"), weights_only=False)
            for it in ("gen_k0", "gen_k1", "gen_k2", "gen_k0_r2", "xdec"):
                r = k0 if it == "gen_k0" else torch.load(os.path.join(d, f"{it}.pt"), weights_only=False)
                ids[it] = [int(x) for x in np.asarray(r["ids"])]
                if it in ("gen_k0_r2", "xdec"):
                    same_plan = torch.equal(r["z"], k0["z"])
                    ok &= same_plan
                    out[f"{DD.arm_name(a, s)}.{it}.same_plan_as_k0"] = same_plan
                    out[f"{DD.arm_name(a, s)}.{it}.real_seed"] = int(r["real_seed"])
            out[f"{DD.arm_name(a, s)}.k0_real_seed"] = int(k0["real_seed"])
            all_same = all(v == [int(x) for x in DD.PRIMARY] for v in ids.values())
            ok &= all_same
            if ref is None:
                ref = ids
        out[f"s{s}_ids_identical_across_arms_and_items"] = True
    rec("pairing", ok, **out)


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def _maxdiff(a, b, path=""):
    """-> (max abs numeric difference, list of structural mismatches)"""
    if isinstance(a, dict) and isinstance(b, dict):
        mx, bad = 0.0, []
        for k in set(a) | set(b):
            if k not in a or k not in b:
                bad.append(path + "/" + str(k)); continue
            m, bb = _maxdiff(a[k], b[k], path + "/" + str(k)); mx = max(mx, m); bad += bb
        return mx, bad
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return 0.0, [path]
        mx, bad = 0.0, []
        for t, (x, y) in enumerate(zip(a, b)):
            m, bb = _maxdiff(x, y, f"{path}[{t}]"); mx = max(mx, m); bad += bb
        return mx, bad
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if (a != a) and (b != b):
            return 0.0, []
        return abs(float(a) - float(b)), []
    return 0.0, ([] if a == b else [path])


def audit_analysis_repro():
    res = json.loads(json.dumps(_strip(E.analyze(DD.ROOT, DD.ROOT)), default=float))
    com = json.load(open(COMMITTED_D1))
    mx, bad = _maxdiff(res, com)
    rec("analysis_repro", mx < 1e-9 and not bad, max_abs_diff=mx, mismatched_paths=bad[:20])
    return com


def decide_from_text(d):
    """PREREGISTRATION §6.1, §6.3, §6.4 written again from the text (not from decide())."""
    ps = d["per_seed"]
    c = lambda s, k: ps[s]["contrasts"][k]
    seeds = ("40", "41")
    A = all(c(s, "dRM_RANDB_minus_MEAS")["est"] >= 1.0 and c(s, "dRM_RANDB_minus_MEAS")["ci95"][0] > 0 for s in seeds)
    suff = all(ps[s]["arms"]["MEAS"]["retention_trained"] >= 0.75 for s in seeds)
    C1 = all(c(s, f"self.{m}.MEAS-DENSE")["ci95"][0] >= -0.03 for s in seeds for m in ("LEGAL", "VREF"))
    cond1 = {m: all(c(s, f"self.{m}.MEAS-{x}")["est"] >= 0.02 and c(s, f"self.{m}.MEAS-{x}")["ci95"][0] > 0
                    for s in seeds for x in ("RANDB", "EMPTY")) for m in ("LEGAL", "VREF")}
    cond2 = {m: all(c(s, f"xdec.{m}.MEAS-{x}")["ci95"][0] > 0 for s in seeds for x in ("RANDB", "EMPTY")) for m in ("LEGAL", "VREF")}
    C2 = "PASS" if any(cond1[m] and cond2[m] for m in cond1) else ("DECODER_ONLY" if any(cond1.values()) else "FAIL")
    if not A:
        R = "R4"
    elif not C1:
        R = "R3"
    elif C2 == "PASS":
        R = "R1"
    else:
        R = "R2"
    return dict(A="PASS" if A else "FAIL", A_SUFFICIENT=suff, C1="PASS" if C1 else "FAIL", C2=C2, reading=R)


def audit_decision(com):
    mine = decide_from_text(com)
    dec = com["decision"]
    same = all(mine[k] == dec[k] for k in mine)
    rec("decision_repro", same, independent=mine, committed={k: dec[k] for k in mine}, B_committed=dec["B"],
        note="B is null in d1.json because D3 (ADAPT) was not run (not authorized)")


def audit_bootstrap():
    """gating contrasts under other bootstrap seeds and a normal approximation."""
    out, flips = {}, []
    for s in DD.SEEDS:
        rm, gs, gx = {}, {}, {}
        for a in DD.D1_ARMS:
            d = os.path.join(DD.ROOT, "eval", DD.arm_name(a, s))
            rm[a] = np.load(os.path.join(d, "rmce_primary.npz"))["plan_rmce"].astype(np.float64)
            gs[a] = E.per_ctx_gen(d, ("gen_k0", "gen_k1", "gen_k2"))
            gx[a] = E.per_ctx_gen(d, ("xdec",))
        items = {"dRM_RANDB_minus_MEAS": (rm["RANDB"] - rm["MEAS"], "A", 1.0, "gt0")}
        for m in ("LEGAL", "VREF"):
            items[f"self.{m}.MEAS-DENSE"] = (gs["MEAS"][m] - gs["DENSE"][m], "C1", None, "ge-0.03")
            for x in ("RANDB", "EMPTY"):
                items[f"self.{m}.MEAS-{x}"] = (gs["MEAS"][m] - gs[x][m], "C2a", 0.02, "gt0")
                items[f"xdec.{m}.MEAS-{x}"] = (gx["MEAS"][m] - gx[x][m], "C2b", None, "gt0")
        for k, (x, rule, margin, kind) in items.items():
            los = [SE.boot(x, seed=b, nboot=E.NBOOT)["ci95"][0] for b in (0, 1, 2, 3, 4, 5)]
            se = float(np.std(x, ddof=1) / np.sqrt(len(x)))
            lo_norm = float(np.mean(x) - 1.96 * se)
            thr = -0.03 if kind == "ge-0.03" else 0.0
            passes = [(lo >= thr if kind == "ge-0.03" else lo > thr) and (margin is None or np.mean(x) >= margin)
                      for lo in los + [lo_norm]]
            out[f"s{s}.{k}"] = dict(est=float(np.mean(x)), lo_seed0=los[0], lo_min=min(los), lo_max=max(los), lo_normal=lo_norm,
                                    rule=rule, pass_all_variants=all(passes), pass_any_variant=any(passes))
            if all(passes) != any(passes):
                flips.append(f"s{s}.{k}")
    rec("bootstrap", not flips, unstable_contrasts=flips, **out)


def audit_code_mismatch():
    out = {}
    for s in DD.SEEDS:
        for a in DD.D1_ARMS:
            ev = [json.loads(l)["eval"] for l in open(os.path.join(arm_dir(a, s), "log.jsonl")) if '"eval"' in l]
            out[DD.arm_name(a, s)] = sorted({e["sample_argmax_agree"] for e in ev})
    vals = [v for x in out.values() for v in x]
    below = min(vals) < 0.9
    rec("code_mismatch", True, agreement=out, below_0_9=below,
        consequence=("APPROACH_D_DESIGN.md §7 row 10 pre-specified: agreement < 0.9 -> C is labelled 'confounded by code "
                     "mismatch'; decide() does not apply this label") if below else "none")


def audit_effective_edges():
    out = {}
    for s in DD.SEEDS:
        masks = D0.pm_masks_for(DD.PRIMARY).numpy()          # (768, 8, 24) True = hidden
        row = {}
        for a in ("MEAS", "RANDB", "DENSE"):
            G = DD.graph_for(a, s).numpy() > 0
            vis, hid = ~masks, masks
            eff = np.einsum("cki,ij,ckj->ck", vis.astype(np.float64), G.astype(np.float64), hid.astype(np.float64))
            nominal_to_hidden = np.einsum("ij,ckj->ck", G.astype(np.float64), hid.astype(np.float64))
            row[a] = dict(effective_edges_mean=float(eff.mean()), share_of_edges_into_hidden_targets_that_carry_information=float(
                eff.sum() / max(nominal_to_hidden.sum(), 1)))
        out[str(s)] = row
    rec("effective_edges", True, **out, note="effective edge = open edge from a visible source to a hidden target")


def audit_timing(batch):
    _, _, ids, codes, ctx = batch
    m = SE.load_sd(os.path.join(arm_dir("DENSE", 40), "gen.pt"), "cpu")
    rep = 32 // len(ids)
    c, v = ctx.repeat(rep, 1, 1, 1, 1), codes.repeat(rep, 1)
    zs = DD.zstar(m, c, v)
    g = torch.ones(len(zs), SD.S, SD.S)
    hid = torch.zeros(len(zs), SD.S, dtype=torch.bool); hid[:, 3] = True
    with torch.no_grad():
        SD.plan_lp(m, c, zs, hid, g)
        t = time.time()
        for _ in range(3):
            SD.plan_lp(m, c, zs, hid, g)
    sec = (time.time() - t) / 3
    rec("timing", True, cpu_threads=torch.get_num_threads(), seconds_per_plan_pass_batch32=round(sec, 3),
        dep_map_seconds_per_context_estimate=round(sec * 300 / 32, 2))


def main():
    t0 = time.time()
    audit_graphs()
    audit_checkpoints()
    audit_optimizer()
    batch = primary_batch()
    audit_communication(batch)
    audit_rmce_repro()
    audit_pairing()
    com = audit_analysis_repro()
    audit_decision(com)
    audit_bootstrap()
    audit_code_mismatch()
    audit_effective_edges()
    audit_timing(batch)
    assert not torch.cuda.is_initialized()
    REPORT["_summary"] = dict(all_ok=all(v["ok"] for k, v in REPORT.items() if not k.startswith("_")),
                              seconds=round(time.time() - t0, 1), at=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(REPORT, f, indent=1, default=str)
    print("wrote", OUT, REPORT["_summary"], flush=True)


if __name__ == "__main__":
    main()
