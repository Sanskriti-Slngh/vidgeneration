"""Which levels carry useful variety and which carry noise? Reads results/factorial_*.jsonl -> results/factorial.md.

For each level and score, the change caused by making that level random:
  alone   : only this level random, against fully soft
  last in : all levels random, against all but this one
  average : Shapley value, the mean change over every order of switching levels on (needs all 2^8 choices)
Works on partial results; missing entries are shown as "-".
"""
import glob, json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 8
SCORES = [("fvd", "FVD", 1), ("energy", "trajectory error (energy distance, px)", 2), ("free_spread", "spread where futures differ, px", 2),
          ("det_spread", "spread where they cannot differ, px", 2), ("identity", "digit identity", 3)]


def shapley(f, k, n=K):
    """f: subset bitmask -> value, defined on all 2^n subsets."""
    tot = 0.0
    for s in range(2 ** n):
        if not s >> k & 1:
            b = bin(s).count("1")
            tot += math.factorial(b) * math.factorial(n - b - 1) / math.factorial(n) * (f[s | 1 << k] - f[s])
    return tot


def main():
    rows = {}
    for p in glob.glob(os.path.join(ROOT, "results", "factorial_*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            rows.setdefault((r["run"], r["split"]), {})[r["mask"]] = r
    L = ["# Which levels should be random?", ""]
    for (run, split), R in sorted(rows.items()):
        full = (1 << K) - 1
        L += [f"## {run}, {split}: {len(R)} of 256 choices measured", ""]
        for key, label, nd in SCORES:
            g = lambda m: R[m][key] if m in R else None
            d = lambda a, b: "-" if a is None or b is None else f"{a - b:+.{nd}f}"
            L += [f"**{label}**: fully soft {'-' if g(0) is None else round(g(0), nd)}, all random {'-' if g(full) is None else round(g(full), nd)}", "",
                  "| | " + " | ".join(f"L{k}" for k in range(K)) + " |", "|---|" + "---|" * K,
                  "| alone | " + " | ".join(d(g(1 << k), g(0)) for k in range(K)) + " |",
                  "| last in | " + " | ".join(d(g(full), g(full ^ 1 << k)) for k in range(K)) + " |",
                  "| average | " + " | ".join(f"{shapley({m: r[key] for m, r in R.items()}, k):+.{nd}f}" if len(R) == 256 else "-" for k in range(K)) + " |", ""]
        for key, label, nd in SCORES[:2]:
            best = sorted(R.values(), key=lambda r: r[key])[:8]
            L += [f"Lowest {label}:", "", "| random levels | " + " | ".join(s[1] for s in SCORES) + " |", "|---|" + "---|" * len(SCORES)]
            L += [f"| {','.join(map(str, r['random_levels'])) or 'none'} | " + " | ".join(f"{r[s[0]]:.{s[2]}f}" for s in SCORES) + " |" for r in best] + [""]
    open(os.path.join(ROOT, "results", "factorial.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
