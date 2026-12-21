"""Read members of a remote tar by byte range: only names, text and encodings, never the whole shard."""
import sys, urllib.parse, requests, json, os
S = requests.Session()
def rng(u, a, n):
    r = S.get(u, headers={"Range": f"bytes={a}-{a+n-1}"}, timeout=60); r.raise_for_status(); assert r.status_code == 206; return r.content
def members(u, limit):
    p = 0
    for _ in range(limit):
        h = rng(u, p, 512); name = h[:100].split(b"\0")[0].decode(); 
        if not name: return
        size = int(h[124:136].strip(b"\0 ") or b"0", 8); yield name, p + 512, size, chr(h[156]); p += 512 + (size + 511) // 512 * 512
if __name__ == "__main__":
    u = sys.argv[1]
    for n, o, s, t in members(u, int(sys.argv[2])): print(n, o, s, t, rng(u, o, min(s, 400)) if s < 5000 else "")
