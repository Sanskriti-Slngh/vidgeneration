"""Two-level deterministic Euler schedules (DESIGN_v3 section 7.1). f = 1 -> N = 16 calls, f = 2 -> N = 32."""
import torch
import config3 as K
from config3 import C


class State:
    def __init__(s, x3, x2, s3, s2):
        s.x = [x3, x2]
        s.s = [float(s3), float(s2)]

    def clone(s):
        return State(s.x[0].clone(), s.x[1].clone(), *s.s)


def model_fn(net, chunk=1024):
    @torch.no_grad()
    def f(cond, x3, x2, s3, s2, blind):
        o3, o2 = [], []
        for i in range(0, cond.shape[0], chunk):
            sl = slice(i, i + chunk)
            n = cond[sl].shape[0]
            a, b = net(cond[sl], x3[sl], x2[sl], torch.full((n,), s3, device=cond.device),
                       torch.full((n,), s2, device=cond.device),
                       torch.full((n,), bool(blind), device=cond.device, dtype=torch.bool))
            o3.append(a); o2.append(b)
        return torch.cat(o3), torch.cat(o2)
    return f


def call(fn, cond, st, moves, blind, log):
    v = fn(cond, st.x[0], st.x[1], st.s[0], st.s[1], blind)
    for l, s_to in moves.items():
        st.x[l] = st.x[l] + (s_to - st.s[l]) * v[l]
        st.s[l] = float(s_to)
    log.append(dict(moves={int(k): float(x) for k, x in moves.items()}, blind=bool(blind)))


def ramp(a, b, n):
    return [a + (b - a) * (k + 1) / n for k in range(n)]


def renoise(st, l, sigma, eps):
    assert st.s[l] == 0.0
    st.x[l] = (1 - sigma) * st.x[l] + sigma * eps
    st.s[l] = float(sigma)


def start(noise):
    return State(noise["e3"].clone(), noise["e2"].clone(), 1.0, 1.0)


def prefix(fn, cond, noise, f, log):
    """Calls 1-12f: L3 1->0 (6f), then L2 1->0 (6f). Returns state D."""
    st = start(noise)
    for s in ramp(1.0, 0.0, 6 * f):
        call(fn, cond, st, {0: s}, False, log)
    for s in ramp(1.0, 0.0, 6 * f):
        call(fn, cond, st, {1: s}, False, log)
    return st


def frozen_cascade(fn, cond, noise, f, log):
    st = start(noise)
    for s in ramp(1.0, 0.0, 6 * f):
        call(fn, cond, st, {0: s}, False, log)
    for s in ramp(1.0, 0.0, 10 * f):
        call(fn, cond, st, {1: s}, False, log)
    return st


def joint(fn, cond, noise, f, log):
    st = start(noise)
    for s in ramp(1.0, 0.0, 16 * f):
        call(fn, cond, st, {0: s, 1: s}, False, log)
    return st


def revise_from(fn, cond, D, noise, f, log, blind=False):
    st = D.clone()
    renoise(st, 0, K.SIGMA_R, noise["e3r"])
    for s in ramp(K.SIGMA_R, 0.0, 2 * f):
        call(fn, cond, st, {0: s}, blind, log)
    renoise(st, 1, K.SIGMA_R, noise["e2r"])
    for s in ramp(K.SIGMA_R, 0.0, 2 * f):
        call(fn, cond, st, {1: s}, False, log)
    return st


def layout_only_from(fn, cond, D, noise, f, log):
    st = D.clone()
    renoise(st, 1, K.SIGMA_R, noise["e2r"])
    for s in ramp(K.SIGMA_R, 0.0, 4 * f):
        call(fn, cond, st, {1: s}, False, log)
    return st


def joint_from(fn, cond, D, noise, f, log):
    st = D.clone()
    renoise(st, 0, K.SIGMA_R, noise["e3r"])
    renoise(st, 1, K.SIGMA_R, noise["e2r"])
    for s in ramp(K.SIGMA_R, 0.0, 4 * f):
        call(fn, cond, st, {0: s, 1: s}, False, log)
    return st


def traj_from_concept(fn, cond, x3, noise, f, log):
    """Given a clean concept: L2 1->0 in 10f calls (cascade L2 phase; also the oracle diagnostic)."""
    st = State(x3.clone(), noise["e2"].clone(), 0.0, 1.0)
    for s in ramp(1.0, 0.0, 10 * f):
        call(fn, cond, st, {1: s}, False, log)
    return st


def concept_from_traj(fn, cond, x2, noise, f, log, blind=False):
    """Given a clean trajectory: L3 1->0 in 6f calls."""
    st = State(noise["e3"].clone(), x2.clone(), 1.0, 0.0)
    for s in ramp(1.0, 0.0, 6 * f):
        call(fn, cond, st, {0: s}, blind, log)
    return st


def make_noise(n, seed, dev):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=g).to(dev)
    return dict(e3=r(n, 2, C.D3), e2=r(n, 2, C.T, K.D_STATE), e3r=r(n, 2, C.D3), e2r=r(n, 2, C.T, K.D_STATE))


def sub_noise(noise, idx):
    return {k: v[idx] for k, v in noise.items()}
