"""PPL-3 training wrapper (PROTOCOL_PPL3.md §2): study3/ppl2/train_p2.py UNCHANGED in its recipe (240k videos, batch 32,
AdamW, cosine, fp16 autocast + GradScaler, stream Source(1000 * seed), torch seed = seed, 40% prior rows), with the
PPL-3 ledger and checkpoints under runs/s3/ppl3/gen_<name>. The only new option used is --prior_path:
  LAT40SG_s{40,41}   --arm lat40 --prior_path blocked      (matched: PPL-2 LAT40_s{40,41}, path open = default)
  C0ST_s{40,41}      --arm cat --beta 0 --prior_path open  (matched: PPL-2 C0_s{40,41}, path blocked = default)
usage: venv python rncm/study3/ppl3/p3train.py --arm ... --name ... --seed ... --prior_path ..."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3common as Q  # noqa: E402  (PPL-3 ledger; asserts)
import train_p2 as TP  # noqa: E402  (its import-time assert checks the PPL-3 routing)
Q.redirect_outputs()
assert TP.P.RUNS == Q.RUNS and TP.ledger.PATH == Q.LEDGER_P3 and TP.ledger.CAP_H == 8.0
# 2026-12-28: every (re)started worker must run the retrying ledger I/O (RETRY_VERSION 2; the 17:14 crash fix)
assert getattr(TP.ledger, "RETRY_VERSION", 0) >= 2, "stale ledger module"
print(f"ledger RETRY_VERSION {TP.ledger.RETRY_VERSION}; pause file {os.environ.get('RNCM_PAUSE_FILE')}", flush=True)

if __name__ == "__main__":
    TP.main()
