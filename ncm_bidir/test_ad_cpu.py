"""CPU tests of the adaptive-revision transitions (DESIGN_adaptive.md, Phase 2 tests 1-8)."""
import json, os, numpy as np, torch
import paths
import sc_core as C, sc_data as SD, sc_run as RN, ad_core as A

if __name__ == "__main__":
    dev = torch.device("cpu")
    tok, g = RN.load_frozen(dev)
    tau = {int(k): v for k, v in json.load(open(os.path.join(paths.RESULTS, "selfcorr_gates.json")))["tau"].items()}
    eq = RN.make_eq(tok, tau)
    pool = SD.det_pool("dev")
    x = SD.render_batch(pool, np.arange(3), dev)
    z_ctx = tok.encode_latent(x[:, :5])
    torch.manual_seed(3)
    f0 = C.draft_feats(g, tok, z_ctx, fine_levels=A.FINE)
    # 1 teacher-forced state of the drawn codes == native draft
    s0 = A.state_feats(g, tok, f0["pkv"], f0["prefix_h"], A.codes_of(f0))
    assert torch.equal(s0["zhat"], f0["zhat"])
    for k in list(C.COARSE) + list(A.FINE):
        assert torch.equal(s0["h"][k], f0["h"][k]) and torch.equal(s0["vec"][k], f0["vec"][k]) and torch.equal(s0["stats"][k], f0["stats"][k]), k
    for k in C.COARSE:
        assert torch.equal(s0["logits"][k], f0["logits"][k])
    # 8 candidates exclude the current code and are distinct
    cd = A.candidates(s0, tok, eq)
    for k in C.COARSE:
        cc = cd[k]["codes"]
        assert not (cc == s0["codes"][k][..., None]).any()
        assert (cc.sort(-1).values.diff(dim=-1) != 0).all()
    # 2 one EDIT: exactly one code changes, latent == rerun on the edited codes; 3 STOP no-op
    e = [(1, 2, int(cd[1]["codes"][0, 2, 1])), None, (2, 5, int(cd[2]["codes"][2, 5, 0]))]
    s1 = A.step(g, tok, s0, e)
    diff = sum(int((s1["codes"][k] != s0["codes"][k]).sum()) for k in C.COARSE)
    assert diff == 2, diff
    assert torch.equal(s1["zhat"], C.rerun(g, tok, A.codes_of(s1), s0["pkv"]))
    assert torch.equal(s1["zhat"][1], s0["zhat"][1]) and all(torch.equal(s1["h"][k][1], s0["h"][k][1]) for k in s0["h"])
    assert A.step(g, tok, s0, [None, None, None]) is s0
    # 4 path independence
    s2 = A.step(g, tok, s1, [(0, 0, int(A.candidates(s1, tok, eq)[0]["codes"][0, 0, 0])), None, None])
    s2b = A.state_feats(g, tok, s0["pkv"], s0["prefix_h"], A.codes_of(s2))
    assert torch.equal(s2["zhat"], s2b["zhat"]) and all(torch.equal(s2["h"][k], s2b["h"][k]) for k in s2["h"])
    # 5 fine regeneration without changed inputs is a no-op
    s0b = A.state_feats(g, tok, s0["pkv"], s0["prefix_h"], A.codes_of(s0))
    assert torch.equal(s0b["zhat"], s0["zhat"]) and all(torch.equal(s0b["h"][k], s0["h"][k]) for k in A.FINE)
    # 6 an L0 edit changes the L1/L2 logits and fine states, keeps the L1/L2 codes
    s3 = A.step(g, tok, s0, [(0, 0, int(cd[0]["codes"][0, 0, 0])), None, None])
    assert torch.equal(s3["codes"][1], s0["codes"][1]) and torch.equal(s3["codes"][2], s0["codes"][2])
    dl1 = (s3["logits"][1][0] - s0["logits"][1][0]).abs().max().item()
    dfine = (s3["h"][3][0] - s0["h"][3][0]).abs().max().item()
    assert dl1 > 0 and dfine > 0
    # 7 blind value invariant to fine tokens, cross not
    net = A.ValueNet(tok.vq.lens).eval()
    torch.manual_seed(0)
    for p_ in net.parameters():
        p_.data.add_(torch.randn_like(p_) * 0.02)
    fp = dict(s0, h=dict(s0["h"]), vec=dict(s0["vec"]))
    for k in A.FINE:
        fp["h"][k] = s0["h"][k] + torch.randn_like(s0["h"][k]); fp["vec"][k] = s0["vec"][k] + torch.randn_like(s0["vec"][k])
    _, vec, feats, _, _ = A.flat_cands(cd, tok.vq.lens)
    with torch.no_grad():
        qb = net.q(net.hidden(s0, "blind"), vec, feats) - net.q(net.hidden(fp, "blind"), vec, feats)
        qc = net.q(net.hidden(s0, "cross"), vec, feats) - net.q(net.hidden(fp, "cross"), vec, feats)
    assert qb.abs().max().item() == 0.0 and qc.abs().max().item() > 0, (qb.abs().max(), qc.abs().max())
    # policies return valid edits
    gen = torch.Generator().manual_seed(0)
    for name, ed in (("random", A.pol_random(s0, tok, eq, gen)), ("fixed", A.pol_fixed(s0, tok)), ("conf", A.pol_conf(s0, tok)),
                     ("learned", A.pol_learned(s0, tok, eq, net, "cross", forced=True))):
        for b, e_ in enumerate(ed):
            if e_ is not None:
                assert e_[2] != int(s0["codes"][e_[0]][b, e_[1]]), (name, e_)
    print(dict(l1_logit_change_after_L0_edit=round(dl1, 4), fine_h_change=round(dfine, 4), blind_maxdiff=0.0,
               cross_maxdiff=round(qc.abs().max().item(), 4), params=sum(p_.numel() for p_ in net.parameters())))
    print("adaptive CPU tests passed")
