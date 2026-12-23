import json, os, time
import torch

import paths

LEDGER = os.path.join(paths.RESULTS, "gpu_ledger.json")
BUDGET_TRAIN_MIN, BUDGET_TOTAL_MIN, MEM_CAP_GIB = 30.0, 90.0, 20.0


def ledger(name, seconds, **extra):
    rows = json.load(open(LEDGER)) if os.path.exists(LEDGER) else []
    rows.append(dict(name=name, gpu_sec=round(seconds, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"), **extra))
    json.dump(rows, open(LEDGER, "w"), indent=1)
    return sum(r["gpu_sec"] for r in rows) / 60


def used_min():
    return sum(r["gpu_sec"] for r in json.load(open(LEDGER))) / 60 if os.path.exists(LEDGER) else 0.0


def dump(obj, name):
    with open(os.path.join(paths.RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def setup_gpu():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(MEM_CAP_GIB / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    return torch.device("cuda")
