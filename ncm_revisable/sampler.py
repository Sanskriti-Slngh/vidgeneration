"""Inference schedules (DESIGN v2 section 7). Deterministic Euler; every call processes all tokens."""
import torch
import config as C


class State:
    def __init__(s, x3, x2, x1, s3, s2, s1):
        s.x = [x3, x2, x1]
        s.s = [float(s3), float(s2), float(s1)]

    def clone(s):
        return State(*(t.clone() for t in s.x), *s.s)


@torch.no_grad()
def call(net, cond, st, moves, blind, log, chunk=256):
    """One model call. moves: {level_index: sigma_to} for levels that step (0=L3, 1=L2, 2=L1).
    Held levels are fed their current state at their current sigma."""
    B = cond.shape[0]
    dev = cond.device
    outs = [[], [], []]
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        n = cond[sl].shape[0]
        sig = [torch.full((n,), v, device=dev) for v in st.s]
        bl = torch.full((n,), bool(blind), device=dev, dtype=torch.bool)
        with torch.autocast("cuda", dtype=torch.float16):
            o = net(cond[sl], st.x[0][sl], st.x[1][sl], st.x[2][sl], *sig, bl)
        for l in range(3):
            outs[l].append(o[l].float())
    v = [torch.cat(o) for o in outs]
    for l, s_to in moves.items():
        st.x[l] = st.x[l] + (s_to - st.s[l]) * v[l]
        st.s[l] = float(s_to)
    log.append(dict(moves={int(k): float(x) for k, x in moves.items()}, blind=bool(blind)))
    return v


def ramp(a, b, n):
    return [a + (b - a) * (k + 1) / n for k in range(n)]


def renoise(st, l, sigma, eps):
    assert st.s[l] == 0.0, "re-noising expects a clean level"
    st.x[l] = (1 - sigma) * st.x[l] + sigma * eps
    st.s[l] = float(sigma)


def prefix(net, cond, noise, log):
    """Calls 1-12 shared by cascade, revise and blind: L3 1->0 (6), then L2 1->0 (6). Returns state D."""
    st = State(noise["e3"].clone(), noise["e2"].clone(), noise["e1"].clone(), 1.0, 1.0, 1.0)
    for s in ramp(1.0, 0.0, 6):
        call(net, cond, st, {0: s}, False, log)
    for s in ramp(1.0, 0.0, 6):
        call(net, cond, st, {1: s}, False, log)
    return st


def cascade_from(net, cond, D, noise, log):
    st = D.clone()
    for s in ramp(1.0, 0.0, 12):
        call(net, cond, st, {2: s}, False, log)
    return st


def revise_from(net, cond, D, noise, log, blind=False):
    st = D.clone()
    renoise(st, 0, C.SIGMA_R, noise["e3r"])
    for s in ramp(C.SIGMA_R, 0.0, 2):
        call(net, cond, st, {0: s}, blind, log)
    renoise(st, 1, C.SIGMA_R, noise["e2r"])
    for s in ramp(C.SIGMA_R, 0.0, 2):
        call(net, cond, st, {1: s}, False, log)
    for s in ramp(1.0, 0.0, 8):
        call(net, cond, st, {2: s}, False, log)
    return st


def joint(net, cond, noise, log):
    st = State(noise["e3"].clone(), noise["e2"].clone(), noise["e1"].clone(), 1.0, 1.0, 1.0)
    for s in ramp(1.0, 0.0, 24):
        call(net, cond, st, {0: s, 1: s, 2: s}, False, log)
    return st


def joint_from(net, cond, D, noise, log):
    st = D.clone()
    renoise(st, 0, C.SIGMA_R, noise["e3r"])
    renoise(st, 1, C.SIGMA_R, noise["e2r"])
    for a, b in zip(ramp(C.SIGMA_R, 0.0, 12), ramp(1.0, 0.0, 12)):
        call(net, cond, st, {0: a, 1: a, 2: b}, False, log)
    return st


def oracle(net, cond, L3_valid, noise, log):
    """Diagnostic: a valid generator concept for the condition, then cascade calls 7-24."""
    st = State(L3_valid.clone(), noise["e2"].clone(), noise["e1"].clone(), 0.0, 1.0, 1.0)
    for s in ramp(1.0, 0.0, 6):
        call(net, cond, st, {1: s}, False, log)
    for s in ramp(1.0, 0.0, 12):
        call(net, cond, st, {2: s}, False, log)
    return st


def make_noise(n, seed, dev):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=g).to(dev)
    return dict(e3=r(n, 2, C.D3), e2=r(n, 2, C.T, 32, 32), e1=r(n, 3, C.T, 32, 32),
                e3r=r(n, 2, C.D3), e2r=r(n, 2, C.T, 32, 32))


def sub_noise(noise, idx):
    return {k: v[idx] for k, v in noise.items()}


def sub_state(st, idx):
    return State(st.x[0][idx], st.x[1][idx], st.x[2][idx], *st.s)
