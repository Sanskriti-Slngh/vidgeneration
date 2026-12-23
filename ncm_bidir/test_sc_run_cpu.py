"""CPU dry run of sc_run's stage logic at tiny sizes (no GPU; CUDA calls patched to no-ops). Checks wiring, shapes and that every arm,
statistic and criterion is computed; the numbers themselves mean nothing (untrained corrector, a few contexts)."""
import numpy as np
import torch

import paths  # noqa: F401
import sc_core as C
import sc_data as SD
import sc_run as RN

torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
torch.cuda.max_memory_allocated = lambda *a, **k: 0
DEV = torch.device("cpu")
SD.POOLS["train"].update(n=40, chunk=20_000)
SD.POOLS["dev"].update(n=6, chunk=20_000)
RN.CFG.update(n_tau=128, layers=1, batch=4, overfit_n=8)


class NoDeadline:
    def check(self, where):
        pass


if __name__ == "__main__":
    dl = NoDeadline()
    tok, g = RN.load_frozen(DEV)
    train = SD.det_pool("train")
    eq = RN.make_eq(tok, {0: 0.5, 1: 0.5, 2: 0.5})
    p1 = RN.p1_labels(DEV, tok, g, eq, dl, K=1)
    assert set(p1["criteria"]) == {"P1a_base_error_rates_in_range", "P1b_oracle_selective_improves", "P1c_replacing_correct_codes_unnecessary",
                                   "P1d_labels_beat_random_positions", "ok"}
    print("P1 ok", p1["base_error_rate"], {k: v for k, v in p1["criteria"].items()})
    models = RN.make_models(tok, DEV, (3, 4, 5))
    assert all(torch.equal(a, b) for a, b in zip(models["cross"].state_dict().values(), models["blind"].state_dict().values()))
    opts = {k: RN.make_opt(m, 10) for k, m in models.items()}
    w = C.level_weights(tok.vq.lens)
    for s in range(2):
        lg = RN.train_step(models, opts, tok, g, eq, train, np.arange(4) + 4 * s, 123 + s, DEV, w)
    print("train_step ok", {k: v["loss"] for k, v in lg.items()})
    for m in models.values():
        m.eval()
    ev = RN.eval_contexts(DEV, tok, g, eq, models, train, np.arange(6), 1, 99_000, dl, timing=True)
    arms = set(ev["S"])
    assert arms == {"E0", "E1", "E2", "E3", "E3m", "E4", "E5", "E6", "E7", "E7c", "O1", "O2"}, arms
    for a in ("E1", "E6", "E3m"):   # matched budgets: actual changes equal E4's
        assert abs(ev["transitions"][a]["all"]["changed"] - ev["transitions"]["E4"]["all"]["changed"]) < 1e-6 or ev["transitions"][a]["all"]["changed"] <= ev["transitions"]["E4"]["all"]["changed"], a
    assert "replacement_acc_on_flagged_errors" in ev["transitions"]["E4"]["all"]
    o1 = ev["transitions"]["O1"]["all"]
    assert o1["ci"] == 0 and o1["ii"] == 0, o1           # the oracle fixes every labelled error and keeps every correct code
    print("eval ok", {a: round(float(ev["S"][a]["motion"].mean()), 3) for a in sorted(arms)})
    print("compute", ev["compute"]["ms_per_video"])
    print("detection L2", ev["detection"]["L2"])
    print("CPU dry run of sc_run passed")
