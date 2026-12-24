"""Checkpointable RNG state for resumable training (user requirement, study-1 approval 2026-12-24): an interrupted and
resumed run must follow the same sampling sequence as an uninterrupted one.

State captured: torch CPU generator, every CUDA generator, Python `random`, numpy's legacy global generator, and the
numpy Generator of each simulator stream (simcoupled.Source.rng). Evaluation / visual-record code runs inside
`isolated()` so it never consumes or reseeds the training streams (sample_record calls torch.manual_seed(0)).
"""
import contextlib, hashlib, random
import numpy as np
import torch


def capture(**streams):
    return dict(torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                py=random.getstate(), np_global=np.random.get_state(),
                streams={k: s.rng.bit_generator.state for k, s in streams.items()})


def restore(st, **streams):
    torch.set_rng_state(st["torch_cpu"])
    if st["torch_cuda"]:
        torch.cuda.set_rng_state_all(st["torch_cuda"])
    random.setstate(st["py"]); np.random.set_state(st["np_global"])
    for k, s in streams.items():
        s.rng.bit_generator.state = st["streams"][k]


@contextlib.contextmanager
def isolated():
    """Run a block without touching the training RNG streams (torch CPU + CUDA, python, numpy global)."""
    py, npg = random.getstate(), np.random.get_state()
    devs = list(range(torch.cuda.device_count()))
    with torch.random.fork_rng(devices=devs):
        yield
    random.setstate(py); np.random.set_state(npg)


def fingerprint(batch, **streams):
    """Short hash of this step's data and of the RNG states that will drive its stochastic choices."""
    h = hashlib.sha1()
    for t in (batch if isinstance(batch, (tuple, list)) else (batch,)):
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    r = hashlib.sha1(torch.get_rng_state().numpy().tobytes())
    for c in (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []):
        r.update(c.numpy().tobytes())
    for k, s in sorted(streams.items()):
        r.update(repr(s.rng.bit_generator.state).encode())
    return h.hexdigest()[:16], r.hexdigest()[:16]
