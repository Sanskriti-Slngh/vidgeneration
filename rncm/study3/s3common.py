"""Study 3 shared setup. Importing this module routes the GPU ledger and the crash log to Study 3's own files
(results/s3/gpu_ledger.json, cap 12.0 union GPU-hours: the approved tier, retries included). It reuses Study 2's pool and
model helpers (s2common) read-only: s2common points the environment at Study 2's ledger when imported, so this module
re-points it, and every ledger call made afterwards (this process and its children) goes to Study 3's ledger.
Study 1's final pool, confirm2 and confirm3 stay sealed (tools/splits.py, s3splits.py)."""
import os, sys

S3 = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(S3)
RES3 = os.path.join(RNCM, "results", "s3")
RUNS3 = os.path.join(RNCM, "runs", "s3")
os.makedirs(RES3, exist_ok=True); os.makedirs(RUNS3, exist_ok=True)
for p in (RNCM, os.path.join(RNCM, "tools"), os.path.join(RNCM, "study2"), S3):
    if p not in sys.path:
        sys.path.insert(0, p)
import s2common as C2  # noqa: E402  (sets Study 2's env; overridden below)

LEDGER3 = os.path.join(RES3, "gpu_ledger.json")
CAP3 = 12.0
os.environ["RNCM_LEDGER"] = LEDGER3
os.environ["RNCM_LEDGER_CAP"] = str(CAP3)
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES3, "cpu_crash_log.jsonl")
import ledger  # noqa: E402
ledger.PATH, ledger.CAP_H = LEDGER3, CAP3
assert ledger.PATH.endswith(os.path.join("s3", "gpu_ledger.json")) and ledger.CAP_H == 12.0, "Study 3 must use its own ledger"

import torch  # noqa: E402
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import tok2  # noqa: E402
import s3splits  # noqa: E402


def _pin_study3_gates():
    """models.py / simcoupled.py / evalmetrics.py put ncm_bidir/ first on sys.path, and ncm_bidir has its own gates.py:
    a later `import gates` would load THAT module. Pin study3/gates.py under the name 'gates' for every Study 3 script."""
    import importlib.util
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates.py")
    m = sys.modules.get("gates")
    if m is not None and os.path.abspath(getattr(m, "__file__", "")) == os.path.abspath(here):
        return m
    spec = importlib.util.spec_from_file_location("gates", here)
    m = importlib.util.module_from_spec(spec)
    sys.modules["gates"] = m
    spec.loader.exec_module(m)
    return m


_pin_study3_gates()

MEM_TRAIN, MEM_EVAL = C2.MEM_TRAIN, C2.MEM_EVAL
TOK_STREAM = C2.TOK_STREAM
dev2, det2, encode, decode, u8, score_chunked, clear_chunks = C2.dev2, C2.det2, C2.encode, C2.decode, C2.u8, C2.score_chunked, C2.clear_chunks


def tok_path(name):
    """Study 3 tokenizers: runs/s3/tok_<name>/tok.pt; frozen seed-0 tokenizers: Study 1 A, Study 2 A_ovr (read-only)."""
    if name == "A":
        return os.path.join(RNCM, "runs", "s1", "tok_A", "tok.pt")
    if name == "A_ovr":
        return os.path.join(RNCM, "runs", "s2", "tok_A_ovr", "tok.pt")
    return os.path.join(RUNS3, f"tok_{name}", "tok.pt")


def tok_arm(name):
    """tokenizer architecture (tok2 arm) of a named tokenizer: A, A_s1 -> A; A_ovr, A_ovr_s1 -> A_ovr."""
    return "A_ovr" if name.startswith("A_ovr") else "A"


def load_tok(name, dev="cuda"):
    t = tok2.make(tok_arm(name))
    t.load_state_dict(torch.load(tok_path(name), map_location="cpu"))
    return t.to(dev).eval()


def study2_gen(name):
    """frozen Study 2 generators (read-only): A_ovr seed 40 = G-HIER seed 40; A_ref240 = A tokenizer seed 0, gen seed 40."""
    return os.path.join(RNCM, "runs", "s2", f"gen_{name}", "gen.pt")
