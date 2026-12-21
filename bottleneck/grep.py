"""Show passages matching a pattern: grep.py 'regex' before after max id ..."""
import re, sys, os
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "papers"); pat, b, a, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
for i in sys.argv[5:]:
    t = open(f"{P}/{i}.txt").read(); r = t.rfind(" References "); t = t[:r] if r > len(t) * .4 else t; e = 0; k = 0; print(f"\n##### {i} {t[:70]}")
    for m in re.finditer(pat, t, flags=re.I):
        if m.start() < e: continue
        print(" >>", t[max(0, m.start() - b):m.start() + a]); e = m.start() + a; k += 1
        if k >= n: break
