"""Study 3: train a tokenizer with Study 2's recipe (study2/train_tok2.py, unchanged and imported read-only) at a new
seed, with GPU time entered in Study 3's ledger. train_tok2 imports s2common, which is already imported (and re-pointed
to Study 3's ledger) by s3common, so the ledger stays Study 3's. --out is required (runs/s3/tok_<name>).
Seed 1 uses stream Source(10_000 + 1000) and torch seed 1: videos and initialization independent of seed 0.
usage: venv python rncm/study3/train_tok3.py --arm A_ovr --seed 1 --out rncm/runs/s3/tok_A_ovr_s1 --label "S3 seed 1"
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402,F401
import ledger  # noqa: E402
import train_tok2  # noqa: E402

if __name__ == "__main__":
    assert "--out" in sys.argv, "--out is required (Study 3 tokenizers live in runs/s3)"
    assert ledger.PATH == C.LEDGER3
    train_tok2.main()
