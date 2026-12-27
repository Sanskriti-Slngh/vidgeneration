"""Gradient-flow and parameter-update check for a training step (added 2026-12-27 after the G-NOISE defect,
REPORT_S3.md §4; required before any future training, PROTOCOL_F2.md §6).

G-NOISE's step ran K candidate forwards under torch.no_grad() INSIDE the training step's autocast region. Autocast
caches the fp16 casts of fp32 weights for the region, the no-grad casts carry no autograd history, and the gradient
forward reused them: 86.4% of the weights (every autocast-cast matmul weight) never received a gradient. Training
"ran" (the loss was finite, checkpoints resumed) and the smoke tests passed, because none checked per-parameter
gradients.

check() runs n_steps of a step function under the EXACT training wrapper of train_gen3.py (CUDA fp16 autocast around
the loss, GradScaler, unscale, clip_grad_norm 1.0, AdamW lr 4e-4 betas (0.9, 0.95) weight decay 0.01) and records per
parameter:
  grad     a finite, non-zero gradient in at least one step (after unscale)
  update   a non-zero GRADIENT-DRIVEN change in at least one non-skipped step: p_new - p_old (1 - lr wd), i.e. the change
           beyond AdamW's decoupled weight decay (which moves every parameter, trained or not)
assert_trainable() fails unless every parameter not listed in `exclude` (name -> reason) has both."""
import contextlib

import torch


def check(gen, step_fn, n_steps=6, lr=4e-4, wd=0.01, device="cuda", autocast=True):
    """step_fn() -> scalar loss (called inside the autocast region, as train_gen3.py). Returns a report dict."""
    gen.train()
    opt = torch.optim.AdamW(gen.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=wd)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    names = [n for n, _ in gen.named_parameters()]
    params = dict(gen.named_parameters())
    got_grad = {n: False for n in names}
    got_upd = {n: False for n in names}
    skipped = 0
    for _ in range(n_steps):
        # autocast False: NO region at all. A region entered with enabled=False still counts as nesting, so regions
        # inside it never clear the cast cache on exit (found while testing the G-NOISE fix, 2026-12-27).
        ctx = torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16) if autocast else contextlib.nullcontext()
        with ctx:
            loss = step_fn()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        for n, p in params.items():
            if p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().sum()) > 0:
                got_grad[n] = True
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        before = {n: p.detach().clone() for n, p in params.items()}
        s0 = scaler.get_scale() if scaler.is_enabled() else 1.0
        cur_lr = opt.param_groups[0]["lr"]
        scaler.step(opt)
        scaler.update()
        if scaler.is_enabled() and scaler.get_scale() < s0:          # inf / nan gradients: the step was skipped
            skipped += 1
            continue
        for n, p in params.items():
            delta = p.detach() - before[n]                               # 0 when AdamW skipped it (grad None)
            resid = p.detach() - before[n] * (1 - cur_lr * wd)           # 0 when only weight decay moved it
            if float(delta.abs().max()) > 0 and float(resid.abs().max()) > 0:
                got_upd[n] = True
    rows = {n: dict(numel=params[n].numel(), grad=got_grad[n], update=got_upd[n]) for n in names}
    tot = sum(r["numel"] for r in rows.values())
    ok = sum(r["numel"] for r in rows.values() if r["grad"] and r["update"])
    comp = {}
    for n, r in rows.items():
        c = ".".join(n.split(".")[:2]) if n.split(".")[0] in ("tf", "post", "emb", "heads") else n.split(".")[0]
        a = comp.setdefault(c, dict(n_params=0, numel=0, with_grad_and_update=0))
        a["n_params"] += 1; a["numel"] += r["numel"]; a["with_grad_and_update"] += int(r["grad"] and r["update"])
    return dict(rows=rows, components=comp, share_of_weights_trained=ok / tot, n_steps=n_steps, skipped_steps=skipped,
                missing=[n for n, r in rows.items() if not (r["grad"] and r["update"])])


def assert_trainable(report, exclude=None):
    """every parameter not in `exclude` (name -> documented reason) must have a gradient and a gradient-driven update."""
    exclude = exclude or {}
    bad = [n for n in report["missing"] if n not in exclude]
    unused_exclusions = [n for n in exclude if n not in report["rows"]]
    assert not unused_exclusions, f"exclusions name unknown parameters: {unused_exclusions}"
    assert report["n_steps"] - report["skipped_steps"] >= 1, "every step was skipped by the GradScaler"
    assert not bad, f"{len(bad)} parameters without gradient or update, e.g. {bad[:8]}"
