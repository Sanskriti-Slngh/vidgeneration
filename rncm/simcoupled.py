"""Noise-coupled SM-MNIST simulator for R-NCM (ARCHITECTURE.md B2).

Dynamics are those of ncm_mac/src/data.py::make_batch (SVG's stochastic Moving MNIST): 64x64 frames, two 32x32 digits,
integer velocities in [-4, 4], and at a wall a new random velocity pointing away from it. The only change is where the
randomness comes from: every bounce of digit d uses entry k of a per-video noise table U[v, d, k] = (u0, u1), with k
counting that digit's bounces. A wall hit at y-low sets dy = 1 + floor(4 u0), dx = -4 + floor(9 u1), and so on, which is
the same uniform law as make_batch's rng.integers calls. So a video is a deterministic function of (context, U), and a
counterfactual partner is the same context with some table entries redrawn:

  single  (arm C) exactly one future draw (d, k) is redrawn (forced to give a different velocity); every later bounce
          keeps its own table entry, now at whatever time it happens.
  rand    (arm D) every future draw of both digits is redrawn.

"Future draw": one consumed at a wall check at t in [4, 13]. Frames 0-4 are the context; a draw at t = 4 changes
frames 5+ only (frame 4 shows the clamped position, not the new velocity), and a draw at t = 14 changes nothing shown.
Both pair kinds use the same contexts (videos with at least one future draw), so C and D differ only in coupling.

Evaluation geometry (a correction to probe.Truth, logged in REVIEW_RESPONSE.md): probe.Truth builds the legal-trajectory
graph from the hidden state AFTER frame 4, which already contains a velocity drawn at t = 4 that the context does not
show. EvalSet builds it from the state BEFORE frame 4's wall check (11 layers, frames 4..14), and draws reference futures
the same way, so every future consistent with the context frames is legal.

Held-out digit-class pairs (M4): {0,7}, {1,8}, {2,5}, {3,9}, {4,6} never appear together in a training video.
"""
import os, pickle, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ncm_bidir")); import paths  # noqa: F401,E402
import torchvision  # noqa: E402  (shim)
from data import DATA_ROOT, load_digits  # noqa: E402
import probe  # noqa: E402

IMG, DIGIT, LIM = 64, 32, 32
T_ALL, N_CTX = 15, 5
KMAX = 40                    # at most 2 draws per frame and digit
HELDOUT = ((0, 7), (1, 8), (2, 5), (3, 9), (4, 6))
FUT_LO, FUT_HI = 4, 13       # draws at these wall checks affect future frames only


def _held_table():
    h = np.zeros((10, 10), bool)
    for a, b in HELDOUT:
        h[a, b] = h[b, a] = True
    return h


HELD = _held_table()
_DIG = {}


def digits(train):
    """(32x32 uint8 glyphs, labels). Cached on disk: load_digits' antialiased CPU resize is one of the torch CPU ops that
    crash intermittently on this VM (REVIEW_RESPONSE.md, environment defect)."""
    if train not in _DIG:
        p = os.path.join(HERE, "runs", f"digits_{'train' if train else 'test'}.npz")
        if os.path.exists(p):
            z = np.load(p)
            _DIG[train] = (z["glyphs"], z["labels"])
        else:
            lab = torchvision.datasets.MNIST(DATA_ROOT, train=train, download=False).targets.numpy()
            g = load_digits(train=train)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez(p, glyphs=g, labels=lab)
            _DIG[train] = (g, lab)
    return _DIG[train]


def sample_ids(rng, n, labels, mode="train"):
    """Glyph ids (n, 2). mode 'train': no held-out class pair; 'heldout': only held-out class pairs; 'any'."""
    if mode == "heldout":
        by_class = [np.flatnonzero(labels == c) for c in range(10)]
        pair = np.array(HELDOUT)[rng.integers(0, len(HELDOUT), n)]
        pair = np.where(rng.random(n)[:, None] < 0.5, pair, pair[:, ::-1])
        return np.stack([np.array([rng.choice(by_class[c]) for c in pair[:, d]]) for d in range(2)], 1)
    ids = rng.integers(0, len(labels), size=(n, 2))
    if mode == "train":
        bad = HELD[labels[ids[:, 0]], labels[ids[:, 1]]]
        while bad.any():
            ids[bad, 1] = rng.integers(0, len(labels), bad.sum())
            bad = HELD[labels[ids[:, 0]], labels[ids[:, 1]]]
    return ids


def sample_state(rng, n):
    """Initial (sx, sy, dx, dy), each (n, 2), as make_batch draws them."""
    sx = rng.integers(0, LIM, size=(n, 2)); sy = rng.integers(0, LIM, size=(n, 2))
    dx = rng.integers(-4, 5, size=(n, 2)); dy = rng.integers(-4, 5, size=(n, 2))
    return np.stack([sx, sy, dx, dy], -1)


def simulate(state, U, T, glyphs=None, t0=0, cnt0=None):
    """state (n, 2, 4) = (sx, sy, dx, dy) before the wall check of frame t0; U (n, 2, KMAX, 2) uniforms in [0, 1).
    -> pos (n, T, 2, 2) drawn (x, y); evt_t (n, 2, KMAX) wall-check time of each consumed draw (-1 unused);
       frames (n, T, 64, 64) float32 if glyphs (n, 2, 32, 32) is given; state before frame t0 + T; counts."""
    n = len(state)
    sx, sy, dx, dy = [state[..., j].copy() for j in range(4)]
    cnt = np.zeros((n, 2), int) if cnt0 is None else cnt0.copy()
    evt = np.full((n, 2, KMAX), -1, int)
    pos = np.zeros((n, T, 2, 2), np.int64)
    frames = None if glyphs is None else np.zeros((n, T, IMG, IMG), np.float32)
    ar, bi = np.arange(DIGIT), np.arange(n)[:, None, None]

    def draw(mask):
        i, d = np.nonzero(mask)
        k = cnt[i, d]
        u = U[i, d, k]
        evt[i, d, k] = t
        cnt[i, d] += 1
        return i, d, u

    for s in range(T):
        t = t0 + s
        lo, hi = sy < 0, sy >= LIM
        if lo.any():
            i, d, u = draw(lo); sy[i, d] = 0
            dy[i, d] = 1 + (u[:, 0] * 4).astype(int); dx[i, d] = -4 + (u[:, 1] * 9).astype(int)
        if hi.any():
            i, d, u = draw(hi); sy[i, d] = LIM - 1
            dy[i, d] = -4 + (u[:, 0] * 4).astype(int); dx[i, d] = -4 + (u[:, 1] * 9).astype(int)
        lo, hi = sx < 0, sx >= LIM
        if lo.any():
            i, d, u = draw(lo); sx[i, d] = 0
            dx[i, d] = 1 + (u[:, 0] * 4).astype(int); dy[i, d] = -4 + (u[:, 1] * 9).astype(int)
        if hi.any():
            i, d, u = draw(hi); sx[i, d] = LIM - 1
            dx[i, d] = -4 + (u[:, 0] * 4).astype(int); dy[i, d] = -4 + (u[:, 1] * 9).astype(int)
        pos[:, s, :, 0], pos[:, s, :, 1] = sx, sy
        if frames is not None:
            for d in range(2):
                frames[bi, s, (sy[:, d, None] + ar)[:, :, None], (sx[:, d, None] + ar)[:, None, :]] += glyphs[:, d]
        sy += dy; sx += dx
    if frames is not None:
        np.clip(frames, 0.0, 1.0, out=frames)
    return dict(pos=pos, evt=evt, frames=frames, state=np.stack([sx, sy, dx, dy], -1), cnt=cnt)


class Source:
    """Training data (MNIST train digits, no held-out class pair). All draws from one numpy Generator per stream."""

    def __init__(self, seed, train=True, mode="train"):
        self.rng = np.random.default_rng(seed)
        self.glyph_bank, self.labels = digits(train)
        self.mode = mode

    def _contexts(self, n):
        ids = sample_ids(self.rng, n, self.labels, self.mode)
        return sample_state(self.rng, n), self.glyph_bank[ids].astype(np.float32) / 255.0, ids

    def single(self, n):
        st, g, _ = self._contexts(n)
        U = self.rng.random((n, 2, KMAX, 2))
        return torch.from_numpy(simulate(st, U, T_ALL, g)["frames"])

    def pairs(self, n, kind):
        """-> frames_a, frames_b (n, 15, 64, 64) and info (changed digit, draw time; -1 for kind 'rand')."""
        assert kind in ("single", "rand")
        out_a, out_b, info, pos_a, pos_b, gl = [], [], [], [], [], []
        need = n
        while need > 0:
            m = int(need * 1.4) + 4
            st, g, _ = self._contexts(m)
            U = self.rng.random((m, 2, KMAX, 2))
            fa = simulate(st, U, T_ALL, g)
            fut = (fa["evt"] >= FUT_LO) & (fa["evt"] <= FUT_HI)  # m, 2, KMAX
            ok = np.flatnonzero(fut.reshape(m, -1).any(1))[:need]
            U2 = U[ok].copy()
            if kind == "single":
                cand = fut[ok].reshape(len(ok), -1)
                pick = np.array([self.rng.choice(np.flatnonzero(c)) for c in cand])
                d, k = pick // KMAX, pick % KMAX
                old = U2[np.arange(len(ok)), d, k]
                new = self.rng.random((len(ok), 2))
                same = ((new[:, 0] * 4).astype(int) == (old[:, 0] * 4).astype(int)) & ((new[:, 1] * 9).astype(int) == (old[:, 1] * 9).astype(int))
                while same.any():  # a redraw that gives the same velocity is not an intervention
                    new[same] = self.rng.random((same.sum(), 2))
                    same = ((new[:, 0] * 4).astype(int) == (old[:, 0] * 4).astype(int)) & ((new[:, 1] * 9).astype(int) == (old[:, 1] * 9).astype(int))
                U2[np.arange(len(ok)), d, k] = new
                info.append(np.stack([d, fa["evt"][ok, d, k]], 1))
            else:
                n_ctx = ((fa["evt"][ok] >= 0) & (fa["evt"][ok] < FUT_LO)).sum(-1)  # draws used by the context, per digit
                kk = np.arange(KMAX)[None, None]
                redraw = kk >= n_ctx[..., None]
                U2 = np.where(redraw[..., None], self.rng.random(U2.shape), U2)
                info.append(np.full((len(ok), 2), -1))
            fb = simulate(st[ok], U2, T_ALL, g[ok])
            assert np.array_equal(fa["frames"][ok, :N_CTX], fb["frames"][:, :N_CTX]), "pair contexts differ"
            out_a.append(fa["frames"][ok]); out_b.append(fb["frames"]); need -= len(ok)
            pos_a.append(fa["pos"][ok]); pos_b.append(fb["pos"]); gl.append(g[ok])
        self.last_pos = (np.concatenate(pos_a), np.concatenate(pos_b))   # (n, 15, 2, 2) true positions
        self.last_glyphs = np.concatenate(gl)                             # (n, 2, 32, 32) digit glyphs (no RNG use)
        return torch.from_numpy(np.concatenate(out_a)), torch.from_numpy(np.concatenate(out_b)), np.concatenate(info)

    def quads(self, n):
        """Composition test (non-interacting world): contexts with a future draw on both digits; x00 factual, x10 / x01
        one digit's draw redrawn, x11 both. -> frames (n, 4, 15, 64, 64) in that order, positions (n, 4, 15, 2, 2)."""
        F_, P_ = [], []
        need = n
        while need > 0:
            m = int(need * 3) + 8
            st, g, _ = self._contexts(m)
            U = self.rng.random((m, 2, KMAX, 2))
            fa = simulate(st, U, T_ALL, g)
            fut = (fa["evt"] >= FUT_LO) & (fa["evt"] <= FUT_HI)
            ok = np.flatnonzero(fut.any(-1).all(-1))[:need]
            vids, poss = [fa["frames"][ok]], [fa["pos"][ok]]
            picks = []
            for d in range(2):
                k = np.array([self.rng.choice(np.flatnonzero(fut[i, d])) for i in ok])
                old = U[ok, d, k]
                new = self.rng.random((len(ok), 2))
                same = ((new * [4, 9]).astype(int) == (old * [4, 9]).astype(int)).all(1)
                while same.any():
                    new[same] = self.rng.random((same.sum(), 2))
                    same = ((new * [4, 9]).astype(int) == (old * [4, 9]).astype(int)).all(1)
                picks.append((k, new))
            for which in ((0,), (1,), (0, 1)):
                U2 = U[ok].copy()
                for d in which:
                    U2[np.arange(len(ok)), d, picks[d][0]] = picks[d][1]
                r = simulate(st[ok], U2, T_ALL, g[ok])
                vids.append(r["frames"]); poss.append(r["pos"])
            F_.append(np.stack(vids, 1)); P_.append(np.stack(poss, 1)); need -= len(ok)
        return torch.from_numpy(np.concatenate(F_)), np.concatenate(P_)


class EvalSet:
    """Fixed evaluation contexts (MNIST test digits) with everything the metrics need.
    frames (n, 15, 64, 64): the recorded video; pos (n, 11, 2, 2): positions in frames 4..14; refs (n, M, 11, 2, 2):
    M independent futures consistent with the context frames; graphs[i][d]: legal-trajectory graph over frames 4..14;
    det (n, 11, 2): frame determined by the context frames; glyphs, labels."""

    def __init__(self, seed, n, M=64, mode="train", K_sim=0):
        rng = np.random.default_rng(seed)
        bank, lab = digits(False)
        ids = sample_ids(rng, n, lab, mode)
        st = sample_state(rng, n)
        g = bank[ids].astype(np.float32) / 255.0
        U = rng.random((n, 2, KMAX, 2))
        ctx = simulate(st, U, 4)                       # frames 0..3, state before frame 4's wall check
        full = simulate(st, U, T_ALL, g)
        self.state4, self.cnt4 = ctx["state"], ctx["cnt"]
        self.frames = torch.from_numpy(full["frames"])
        self.pos = torch.from_numpy(full["pos"][:, 4:]).float()
        self.glyphs, self.labels = torch.from_numpy(g), torch.from_numpy(lab[ids])
        self.n, self.seed, self.mode = n, seed, mode
        self.refs = self.futures(rng, M) if M else None
        self.sim_samples = self.futures(rng, K_sim) if K_sim else None   # a "perfect model", for the coverage ceiling
        self.graphs = self._graphs_chunked()
        self.det = torch.tensor([[[t <= gr["first_bounce"] for gr in self.graphs[i]] for t in range(11)] for i in range(n)])

    def _graphs_chunked(self, chunk=64):
        """Graphs in chunks cached on disk, so a native crash of this VM (REVIEW_RESPONSE.md) loses one chunk only."""
        d = os.path.join(HERE, "runs", "evalsets", f"graphs_{self.seed}_{self.n}_{self.mode}")
        os.makedirs(d, exist_ok=True)
        out = []
        for a in range(0, self.n, chunk):
            p = os.path.join(d, f"{a:05d}.pkl")
            if os.path.exists(p):
                with open(p, "rb") as f:
                    out += pickle.load(f)
                continue
            g = [[probe._graph(tuple(int(v) for v in self.state4[i, k]), 11) for k in range(2)] for i in range(a, min(self.n, a + chunk))]
            with open(p + ".tmp", "wb") as f:
                pickle.dump(g, f)
            os.replace(p + ".tmp", p)
            out += g
        return out

    def futures(self, rng, M):
        """(n, M, 11, 2, 2) positions in frames 4..14, every draw from frame 4's wall check on redrawn."""
        st = np.repeat(self.state4, M, 0)
        U = rng.random((len(st), 2, KMAX, 2))
        return torch.from_numpy(simulate(st, U, 11)["pos"]).float().view(self.n, M, 11, 2, 2)

    @staticmethod
    def cached(name, seed, n, M=64, mode="train", K_sim=0):
        d = os.path.join(HERE, "runs", "evalsets"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{name}_{seed}_{n}_{M}_{mode}_{K_sim}.pkl")
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)
        e = EvalSet(seed, n, M, mode, K_sim)
        with open(p + ".tmp", "wb") as f:
            pickle.dump(e, f)
        os.replace(p + ".tmp", p)
        return e
