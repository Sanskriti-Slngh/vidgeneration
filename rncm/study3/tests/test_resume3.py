"""Resume equivalence for the Study 3 training scripts (Study 1's method, tests/test_resume_repro.py): uninterrupted run
U vs a run hard-exited after step 30 (checkpoints every 20) and resumed R; per-step data / RNG / mask hashes must be
identical. Covers train_tok3 (A_ovr recipe, seed 1) and train_gen3 arms hier, mask, flat, lat, noise, naive (1,920
videos each, frozen A_ovr seed-0 tokenizer). Every run is a ledgered GPU job (Study 3 ledger).
Writes results/s3/resume_repro.json. usage: venv python rncm/study3/tests/test_resume3.py"""
import json, os, sys
S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, S3)
import s3common as C  # noqa: E402
sys.path.insert(0, os.path.join(C.RNCM, "tests"))
import test_resume_repro as T  # noqa: E402

T.HERE = S3
T.ROOT = os.path.join(C.RUNS3, "repro")


def main():
    os.makedirs(T.ROOT, exist_ok=True)
    out = dict(tokenizer_A_ovr_s1=T.compare("tok_A_ovr_s1", "train_tok3.py", ["--arm", "A_ovr", "--seed", "1", "--steps", "60"], "tok.pt"))
    for arm in ("hier", "mask", "flat", "lat", "noise", "naive"):
        out[f"generator_{arm}"] = T.compare(f"gen_{arm}", "train_gen3.py", ["--arm", arm, "--tok", "A_ovr", "--name", f"repro_{arm}",
                                                                           "--videos", "1920"], "gen.pt")
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    json.dump(out, open(os.path.join(C.RES3, "resume_repro.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: (v["passed"] if isinstance(v, dict) else v) for k, v in out.items()}))
    for k, v in out.items():
        if isinstance(v, dict) and not v["passed"]:
            print(k, json.dumps(v)[:3000])
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
