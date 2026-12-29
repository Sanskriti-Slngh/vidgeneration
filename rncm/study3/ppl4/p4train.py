"""PPL-4 training wrapper (PROTOCOL_PPL4.md §2): study3/ppl2/train_p2.py with --arm lat40 --prior_path blocked (PPL-3
LAT40SG's recipe: 240k videos, batch 32, AdamW 4e-4 (0.9, 0.95), wd 0.01, 2% warm-up + cosine, clip 1, fp16 autocast +
GradScaler, stream Source(1000 * seed), torch seed = seed, 40% prior rows, 1,500-step continuous warm-up), with two
hooks: make_model installs selvq.SelVQ (cell options; no parameter, no RNG draw) and make_step uses selvq.step_loss_p4.
Checkpoints, pause / resume, ledger and logs are train_p2's. Extra file: gen_<name>/p4config.json.
usage: venv python rncm/study3/ppl4/p4train.py --select {argmin,sample} --target {hard,soft} --name ... --seed ..."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4common as Q  # noqa: E402  (PPL-4 ledger; thread limits)
Q.set_threads()
import train_p2 as TP  # noqa: E402
import selvq as SV  # noqa: E402
Q.redirect_outputs()
assert TP.P.RUNS == Q.RUNS and TP.ledger.PATH == Q.LEDGER_P4 and TP.ledger.CAP_H == 10.5
assert getattr(TP.ledger, "RETRY_VERSION", 0) >= 2, "stale ledger module"


def main():
    argv = sys.argv[1:]
    sel = argv[argv.index("--select") + 1]; tgt = argv[argv.index("--target") + 1]
    for k in ("--select", "--target"):
        i = argv.index(k); del argv[i:i + 2]
    assert "--arm" not in argv and "--prior_path" not in argv
    seed = int(argv[argv.index("--seed") + 1]); name = argv[argv.index("--name") + 1]
    sys.argv = [sys.argv[0], "--arm", "lat40", "--prior_path", "blocked"] + argv
    orig_model = TP.make_model

    def make_model(a):
        return SV.install(orig_model(a), sel, tgt, seed)
    TP.make_model = make_model
    TP.make_step = lambda arm, model, *x, **k: (lambda ctx, codes, comp=None: SV.step_loss_p4(model, ctx, codes, compute=comp))
    out = os.path.join(Q.RUNS, f"gen_{name}")
    os.makedirs(out, exist_ok=True)
    # data-time instrumentation (PROTOCOL_PPL4.md §5; timing only, the batch is returned unchanged, test_p4 T8a):
    # cumulative wall time inside the CPU simulator (simcoupled.Source.single) -> gen_<name>/dtime.jsonl every 25 calls
    single = TP.S.Source.single
    dt = dict(n=0, sec=0.0, f=open(os.path.join(out, "dtime.jsonl"), "a"))

    def timed_single(self, *x, **k):
        t = time.time()
        r = single(self, *x, **k)
        dt["sec"] += time.time() - t; dt["n"] += 1
        if dt["n"] % 25 == 0:
            dt["f"].write(json.dumps(dict(t=round(time.time(), 2), calls=dt["n"], data_sec=round(dt["sec"], 3), pid=os.getpid())) + "\n")
            dt["f"].flush()
        return r
    TP.S.Source.single = timed_single
    json.dump(dict(select=sel, target=tgt, kappa=SV.KAPPA, unimix=SV.UNIMIX, train_key_seed=SV.TRAIN_KEY + seed,
                   threads=Q.THREADS, base_recipe="train_p2 --arm lat40 --prior_path blocked (PPL-3 LAT40SG)"),
              open(os.path.join(out, "p4config.json"), "w"), indent=1)
    print(f"PPL-4 cell select={sel} target={tgt} kappa={SV.KAPPA}; ledger RETRY_VERSION {TP.ledger.RETRY_VERSION}; "
          f"threads {Q.THREADS}; pause file {os.environ.get('RNCM_PAUSE_FILE')}", flush=True)
    TP.main()


if __name__ == "__main__":
    main()
