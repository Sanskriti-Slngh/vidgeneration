"""Download arXiv papers as text: HTML if there is one, otherwise PDF. get.py id ..."""
import concurrent.futures as cf, html, os, re, subprocess, sys
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "papers")
def one(i):
    out = f"{P}/{i}.txt"
    if os.path.exists(out): return i, os.path.getsize(out), "have"
    h = subprocess.run(["curl", "-sL", "--retry", "3", "-A", "Mozilla/5.0", f"https://arxiv.org/html/{i}"], capture_output=True).stdout.decode("utf8", "replace"); kind = "html"
    t = re.sub(r"<(script|style|annotation[^ >]*).*?</\1>", "", h, flags=re.S); t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))
    if len(t) < 15000:
        kind = "pdf"; f = f"{P}/{i}.pdf"; subprocess.run(["curl", "-sL", "--retry", "3", "-A", "Mozilla/5.0", "-o", f, f"https://arxiv.org/pdf/{i}"]); r = subprocess.run(["pdftotext", "-layout", f, "-"], capture_output=True); t = re.sub(r"\s+", " ", r.stdout.decode("utf8", "replace"))
    open(out, "w").write(t); return i, len(t), kind + " " + t[:90]
with cf.ThreadPoolExecutor(5) as ex:
    for r in ex.map(one, sys.argv[1:]): print(*r)
