"""Download the public vote tables (Rapidata v1 and v2) and build one row per generated video -> data/meta/videos.parquet, votes.parquet."""
import concurrent.futures as cf, glob, json, os, subprocess
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); META = os.path.join(ROOT, "data", "meta")
SETS = {"v1": "Rapidata/image-to-video-physics-human-feedback-benchmark", "v2": "Rapidata/world-models-physics-generation-human-feedback-benchmark"}


def get(url, path):
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSfL", "--retry", "6", "--retry-all-errors", "--connect-timeout", "20", "-o", path + ".tmp", url], check=True); os.replace(path + ".tmp", path)
    return path


def api(url):
    return json.loads(subprocess.run(["curl", "-sSfL", "--retry", "6", "--retry-all-errors", "--connect-timeout", "20", url], check=True, capture_output=True).stdout)


def main():
    jobs = []
    for v, repo in SETS.items():
        os.makedirs(os.path.join(META, v), exist_ok=True)
        tree = api(f"https://huggingface.co/api/datasets/{repo}/tree/main/data?limit=1000")
        info = api(f"https://huggingface.co/api/datasets/{repo}")
        json.dump(dict(repo=repo, revision=info["sha"], modified=info["lastModified"]), open(os.path.join(META, v, "source.json"), "w"))
        jobs += [(f"https://huggingface.co/datasets/{repo}/resolve/{info['sha']}/{t['path']}", os.path.join(META, v, os.path.basename(t["path"]))) for t in tree if t["path"].endswith(".parquet")]
    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: get(*j), jobs))
    rows = []
    for v in SETS:
        d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(META, v, "*.parquet")))], ignore_index=True)
        d = d.drop(columns=[c for c in d if "preview" in c]); d["bench"] = v; d["prompt_tags"] = d["prompt_tags"].map(lambda t: "|".join(t) if t is not None else "")
        d = d.rename(columns={c: c.replace("looks_like_reference", "ref").replace("referenced", "ref") for c in d})
        rows.append(d)
    votes = pd.concat(rows, ignore_index=True); votes.to_parquet(os.path.join(META, "votes.parquet"))
    a = votes[["bench", "prompt", "prompt_tags", "model1", "video1"]].set_axis(["bench", "prompt", "tags", "model", "url"], axis=1)
    b = votes[["bench", "prompt", "prompt_tags", "model2", "video2"]].set_axis(["bench", "prompt", "tags", "model", "url"], axis=1)
    vids = pd.concat([a, b]).drop_duplicates(["bench", "model", "url"]).reset_index(drop=True); vids.to_parquet(os.path.join(META, "videos.parquet"))
    for v, g in vids.groupby("bench"):
        print(v, len(votes[votes.bench == v]), "pairs;", len(g), "videos;", g.model.nunique(), "participants;", g.prompt.nunique(), "prompts")
        print(g.groupby("model").size().to_dict()); print(g.url.head(3).tolist(), g.tags.head(2).tolist())


if __name__ == "__main__":
    main()
