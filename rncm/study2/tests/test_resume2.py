"""Resume equivalence for the Study 2 training scripts (prereg/S2.md section 7), the method of Study 1's
tests/test_resume_repro.py: run once uninterrupted (U) and once hard-exited after step STOP with checkpoints every CK
steps, then resumed (R); per-step data / RNG / mask hashes must be identical at every step (losses and weights may differ
in the last bits: floating-point nondeterminism). Every run is a ledgered GPU job (Study 2 ledger).
Writes results/s2/resume_repro.json. usage: venv python rncm/study2/tests/test_resume2.py"""
import json, os, shutil, subprocess, sys
S2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, S2)
import s2common as C  # noqa: E402
sys.path.insert(0, os.path.join(C.RNCM, "tests"))
import test_resume_repro as T  # noqa: E402

T.HERE = S2
T.ROOT = os.path.join(C.RUNS2, "repro")


def main():
    os.makedirs(T.ROOT, exist_ok=True)
    out = dict(tokenizer_B_res=T.compare("tok_B_res", "train_tok2.py", ["--arm", "B_res", "--steps", "60"], "tok.pt"),
               tokenizer_A_ovr=T.compare("tok_A_ovr", "train_tok2.py", ["--arm", "A_ovr", "--steps", "60"], "tok.pt"),
               generator_B=T.compare("gen_B", "train_gen2.py", ["--arm", "B", "--name", "repro", "--videos", "1920"], "gen.pt"),
               generator_B_fine=T.compare("gen_B_fine", "train_gen2.py", ["--arm", "B", "--name", "repro_fine", "--videos", "1920", "--fine_only"], "gen.pt"))
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    json.dump(out, open(os.path.join(C.RES2, "resume_repro.json"), "w"), indent=1)
    print(json.dumps({k: (v["passed"] if isinstance(v, dict) else v) for k, v in out.items()}))
    for k, v in out.items():
        if isinstance(v, dict) and not v["passed"]:
            print(k, json.dumps(v)[:3000])
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
