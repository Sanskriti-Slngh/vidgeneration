"""One model per lab, by a rule that does not look at the videos: the lab's participant with the highest share of human votes in Rapidata v2
(both questions together). -> data/meta/models.json"""
import json, os
import pandas as pd
META = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "meta")
LAB = {"FLUX": "Black Forest Labs", "Gemini": "Google", "Veo": "Google", "Dreamina": "ByteDance", "Seedance": "ByteDance", "MiniMax": "MiniMax", "Grok": "xAI", "Wan": "Alibaba", "Happy": "Alibaba", "Kling": "Kuaishou",
       "Vidu": "Shengshu", "Pixverse": "AIsphere", "Cosmos": "NVIDIA (open)", "SANA": "NVIDIA (open)", "AlayaWorld": "Alaya Lab (open)", "Dream-X": "Amap (open)"}
v = pd.read_parquet(os.path.join(META, "votes.parquet")); v = v[v.bench == "v2"]
L = []
for q in ("blind", "ref"):
    a, b = v[f"weighted_results_video1_{q}"], v[f"weighted_results_video2_{q}"]; s = a / (a + b)
    L += [pd.DataFrame(dict(model=v.model1, q=q, win=s)), pd.DataFrame(dict(model=v.model2, q=q, win=1 - s))]
w = pd.concat(L).dropna().groupby(["model", "q"]).win.mean().unstack(); w["both"] = w.mean(axis=1)
w["lab"] = [next(l for k, l in LAB.items() if m.startswith(k)) for m in w.index]
best = w.sort_values("both", ascending=False).groupby("lab").head(1)
print(w.sort_values("both", ascending=False).round(3).to_string()); print("\nchosen:", list(best.index))
json.dump({m: r.lab for m, r in best.iterrows()}, open(os.path.join(META, "models.json"), "w"), indent=1)
