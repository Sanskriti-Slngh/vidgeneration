"""Shared helpers for the CPU-only follow-up review of the CGC diagnostic (REVIEW_CGCDIAG.md).

CPU only: existing checkpoints are loaded to the CPU explicitly; CUDA is never initialized (check_no_gpu() asserts it).
CUDA_VISIBLE_DEVICES=-1 is NOT set: with it, this torch 2.9.1 build crashes at random (REPORT_CGCDIAG.md §3.1).
The process lowers its own priority (BELOW_NORMAL) and uses few threads, because the machine is shared.
No training, no optimizer step is kept, nothing is written to any GPU ledger.
"""
import os, sys, ctypes
HERE = os.path.dirname(os.path.abspath(__file__))
CGC = os.path.dirname(HERE)
S3 = os.path.dirname(CGC)
RNCM = os.path.dirname(S3)
THREADS = int(os.environ.get("RNCM_REVIEW_THREADS", "3"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)
try:                                                           # own process only: BELOW_NORMAL_PRIORITY_CLASS
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:
    pass
sys.path.insert(0, os.path.join(S3, "ppl4")); sys.path.insert(0, S3); sys.path.insert(0, RNCM)
import torch  # noqa: E402
torch.set_num_threads(THREADS)
import p4common as Q  # noqa: E402
import p3eval as P3E  # noqa: E402
import p4eval as P4E  # noqa: E402,F401
import selvq as SV  # noqa: E402
import evalmetrics as EM  # noqa: E402
torch.set_num_threads(THREADS)                                 # p4common.set_threads may have changed it
EP, PS, C = P3E.EP, P3E.PS, Q.C
SS, Mo, LG, CG = PS.SS, PS.Mo, EP.LG, EP.CG
M = EM.M
CPU = torch.device("cpu")
OUT = os.path.join(C.RES3, "cgcdiag", "review")
os.makedirs(OUT, exist_ok=True)
RUNS = os.path.join(C.RUNS3, "cgcdiag", "full")
N_S, V, NT = 20, 1024, Mo.N_TOK


def check_no_gpu():
    assert not torch.cuda.is_initialized(), "review scripts must not use the GPU"


def load_cpu(arm, ckpt="gen.pt"):
    """(tok, gen, prior_fn) on the CPU, exactly as p4eval.load / eval_p2.load build them. ckpt: gen.pt or gen_120k.pt."""
    spec = EP.ARMS[arm]
    path = spec["gen"] if ckpt == "gen.pt" else os.path.join(os.path.dirname(spec["gen"]), ckpt)
    tok = C.load_tok("A_ovr", dev="cpu")
    if spec["kind"] == "cat":
        gen = CG.CatGenS()
        gen.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        gen = LG.AOGenS("lat")
        sel, tgt = spec["p4cell"]
        SV.install(gen, sel, tgt, spec["seed"])
        sd = torch.load(path, map_location="cpu")
        if "post.vq.n_fwd" not in sd:
            sd["post.vq.n_fwd"] = torch.zeros((), dtype=torch.long)
        gen.load_state_dict(sd)
    gen = gen.to(CPU).eval()
    return tok, gen, PS.joint_prior(gen)


def encode_cpu(tok, frames):
    import s2common as C2
    x, c = C2.encode(tok, frames, dev="cpu")
    return x.long(), c


_LOC = {}


def detect_cpu(frames, bs=512):
    """frames (n, k, 10, 64, 64) float [0, 1] -> (n, k, 10, 2, 2), the evaluator's locator run on the CPU."""
    if "loc" not in _LOC:
        EM.probe.DEV = "cpu"
        _LOC["loc"] = EM.probe.load_probe()[1].to(CPU).eval()
    n, k, T = frames.shape[:3]
    f = frames.reshape(-1, 64, 64)
    with torch.no_grad():
        out = [_LOC["loc"](f[i:i + bs].float()).float() for i in range(0, len(f), bs)]
    return torch.cat(out).view(n, k, T, 2, 2)
