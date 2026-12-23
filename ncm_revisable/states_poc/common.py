import json, time
from pathlib import Path
import torch
import config3 as K

HERE = Path(__file__).parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
TAU = json.loads((HERE.parent / "pilot" / "p0_validation.json").read_text())["tracker"]["tau_rule"]["tau_R"]


def setup_gpu():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(K.GPU_CAP_GIB / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dev


def ledger(step, seconds, extra=None):
    p = OUT / "gpu_ledger.json"
    L = json.loads(p.read_text()) if p.exists() else []
    L.append(dict(step=step, gpu_seconds=round(seconds, 1), **(extra or {})))
    p.write_text(json.dumps(L, indent=1))
    tot = sum(x["gpu_seconds"] for x in L) / 60
    print(f"[ledger] {step}: {seconds:.1f} s; total {tot:.2f} min of {K.GPU_BUDGET_MIN}")
    return tot


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
