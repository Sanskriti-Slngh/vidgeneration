"""Small decoder (TAEHV, Wan 2.1 layout) with random weights on the GPU through PyTorch. Uses the ncm environment read-only; prints JSON."""
import json, os, sys, time, types
sys.dont_write_bytecode = True; t = types.ModuleType("tqdm"); ta = types.ModuleType("tqdm.auto"); ta.tqdm = type("P", (), dict(__init__=lambda s, x=None, **k: setattr(s, "x", x), __iter__=lambda s: iter(s.x), update=lambda s, n=1: None, close=lambda s: None)); sys.modules.update({"tqdm": t, "tqdm.auto": ta})
import importlib.util, torch
s = importlib.util.spec_from_file_location("taehv", os.path.join(os.path.dirname(os.path.abspath(__file__)), "wanlib", "taehv.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
m = M.TAEHV(checkpoint_path=None, arch_name="taew2_1").to("mps", torch.float16).eval(); out = {}
with torch.no_grad():
    for f in (5, 9):
        x = torch.randn(1, f, 16, 60, 104, device="mps", dtype=torch.float16); T = []
        for i in range(8):
            torch.mps.synchronize(); a = time.perf_counter(); y = m.decode_video(x, parallel=False, show_progress_bar=False); torch.mps.synchronize(); T.append(time.perf_counter() - a)
        out[f] = T[2:]; out[f"shape {f}"] = list(y.shape)
print(json.dumps(out))
