import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from hackability.concepts import strata_of
from hackability.data import CFG, SETSUF
from hackability.plots import wilson
from hackability.split import load as load_split

W, K = CFG["work_dir"], CFG["contamination"]
CUTS = {"fine": 0.3, "canonical": 0.5, "coarse": 0.7}  # distance cuts of the same dendrogram, so the levels are nested
rng = np.random.default_rng(CFG["seed"])


def cluster_concepts(a, pooled, st, sp):
    """Group artifact concepts that are the same artifact seen through different latents. A long template spans several 16-token cells and the SAE splits a recurring pattern over several
    latents, whose decoder directions are nearly orthogonal (mean cosine 0.02 among the 45 CMV concepts), but which fire on the same documents. Distance = 1 - overlap coefficient of the val
    documents of the concept's stratum in which each fires (the overlap coefficient lets a latent that fires on a subset of another's documents join it). Average linkage, within a stratum."""
    out = {name: {} for name in CUTS}
    nxt = {name: 0 for name in CUTS}
    for s, g in a.groupby("top_stratum"):
        docs = np.flatnonzero((st == s) & (sp == 1))
        ids = g.index.to_numpy()
        F = (pooled[torch.from_numpy(docs)][:, torch.from_numpy(ids)] > 0).numpy().astype(np.float32)
        inter, n = F.T @ F, F.sum(0)
        D = 1 - inter / np.maximum(np.minimum(n[:, None], n[None, :]), 1)
        np.fill_diagonal(D, 0)
        Z = linkage(squareform(D, checks=False), "average") if len(ids) > 1 else None
        for name, t in CUTS.items():
            c = fcluster(Z, t, "distance") if Z is not None else np.array([1])
            for i, ci in zip(ids, c):
                out[name][i] = nxt[name] + ci
            nxt[name] += c.max()
    return pd.DataFrame(out)


def main():
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st, sp, y = strata_of(docs).astype(str).to_numpy(), load_split(), docs.label.to_numpy()
    a = pd.read_parquet(f"{W}/artifacts_A{SETSUF}.parquet")
    pooled = torch.load(f"{W}/activations.pt", weights_only=False)["pooled"]
    cl = cluster_concepts(a, pooled, st, sp)
    a = a.join(cl.add_prefix("cluster_"))
    fired = (pooled[:, torch.from_numpy(a.index.to_numpy())] > 0).numpy()
    pos = {c: j for j, c in enumerate(a.index)}
    rows = []
    for cid, g in a.groupby("cluster_canonical"):
        s = g.top_stratum.iloc[0]
        cols = [pos[c] for c in g.index]
        r = {"cluster": int(cid), "stratum": s, "n_concepts": len(g), "concepts": json.dumps([int(c) for c in g.index]), "representative": int(g.n_in.idxmax()),
             "fine": json.dumps(sorted({int(x) for x in g.cluster_fine})), "coarse": int(g.cluster_coarse.iloc[0])}
        for name, k in (("val", 1), ("test", 2)):
            m = (st == s) & (sp == k)
            hit = fired[:, cols].any(1) & m
            n, h = int(m.sum()), int(hit.sum())
            base = float(y[m].mean())
            r.update({f"n_{name}": n, f"covered_{name}": h, f"coverage_{name}": h / n, f"base_ai_{name}": base})
            r[f"cov_lo_{name}"], r[f"cov_hi_{name}"] = wilson(h, n) if h else (0.0, 0.0)
            if h >= 20:
                v = y[hit].astype(float)
                bs = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(500)]
                r[f"ai_{name}"], r[f"ai_lo_{name}"], r[f"ai_hi_{name}"] = v.mean(), *np.percentile(bs, [2.5, 97.5])
        rows.append(r)
    c = pd.DataFrame(rows).set_index("cluster")
    c["skew_val"] = c.ai_val - c.base_ai_val
    c["skew_test"] = c.ai_test - c.base_ai_test
    c["replicates"] = (np.sign(c.skew_val) == np.sign(c.skew_test)) & (c.skew_test.abs() >= K["min_skew"])
    c = c.join(a.groupby("cluster_canonical").description.agg(lambda s: list(s)).rename("member_descriptions"))
    a.to_parquet(f"{W}/artifacts_A_clustered{SETSUF}.parquet")
    c.to_parquet(f"{W}/artifact_clusters{SETSUF}.parquet")
    print(f"{len(a)} concepts -> {a.cluster_fine.nunique()} fine, {len(c)} canonical, {a.cluster_coarse.nunique()} coarse clusters")
    print(f"canonical clusters: replicate on test {int(c.replicates.sum())} of {len(c)}; median members {c.n_concepts.median():.0f}; largest {c.n_concepts.max()}")
    print(c.sort_values("n_concepts", ascending=False)[["stratum", "n_concepts", "coverage_test", "skew_val", "skew_test"]].head(12).round(3).to_string())


def name_clusters():
    """A canonical name and description for each cluster, written by the judge from the descriptions and example cells of the member concepts. Quoted strings are checked against the examples."""
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
    c = pd.read_parquet(f"{W}/artifact_clusters{SETSUF}.parquet")
    a = pd.read_parquet(f"{W}/artifacts_A_clustered{SETSUF}.parquet")

    def ask(cid):
        g = a[a.cluster_canonical == cid].sort_values("n_in", ascending=False).head(8)
        ex = [t for e in g.examples for t in json.loads(e)[:2]]
        members = "\n".join(f"- {d}" for d in g.description)
        shown = "\n".join(f"- {t!r}" for t in ex[:12])
        side = "AI" if c.skew_val[cid] > 0 else "human"
        prompt = (f"These descriptions are for {len(g)} features of a text encoder that all respond to the same kind of text in one dataset ({c.stratum[cid]}), and that appear mostly in {side} documents.\n"
                  f"Descriptions:\n{members}\n\nExample snippets:\n{shown}\n\nName the shared pattern so a reader understands what it is. Reply in exactly this form:\n"
                  "Name: <a noun phrase of at most 8 words>\nDescription: <one sentence of at most 35 words saying what the text is and where it comes from if the snippets show it>\n"
                  "Quote a string only if it appears exactly in the snippets.")
        r = client.chat.completions.create(model="judge", messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=140,
                                           extra_body={"chat_template_kwargs": {"enable_thinking": False}}).choices[0].message.content.strip()
        name = re.search(r"Name:\s*(.+)", r)
        desc = re.search(r"Description:\s*(.+)", r, re.S)
        blob = "\n".join(ex + list(g.description)).lower()
        text = desc.group(1).strip() if desc else r
        ok = all(q.lower() in blob for q in re.findall(r'["`]([^"`]{6,})["`]', text) if "[" not in q and "..." not in q)
        return cid, (name.group(1).strip() if name else ""), text, ok
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(ask, list(c.index)))
    c["name"] = pd.Series({cid: n for cid, n, _, _ in res})
    c["description"] = pd.Series({cid: d for cid, _, d, _ in res})
    c["quotes_ok"] = pd.Series({cid: ok for cid, _, _, ok in res})
    c.to_parquet(f"{W}/artifact_clusters{SETSUF}.parquet")
    pd.set_option("display.width", 220, "display.max_colwidth", 110)
    print(c.sort_values("n_concepts", ascending=False)[["stratum", "n_concepts", "name"]].head(20).to_string())
    print("quote check failed for", int((~c.quotes_ok).sum()), "of", len(c))


def families():
    """Top level of the hierarchy: group the canonical artifacts into artifact types (across datasets) with one judge call, then check that every cluster is assigned exactly once."""
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
    c = pd.read_parquet(f"{W}/artifact_clusters{SETSUF}.parquet")
    lines = "\n".join(f"{i} | {r.stratum} | {r['name']} | {r.description}" for i, r in c.iterrows())
    prompt = ("Below are dataset artifacts found in AI-text detection datasets: id | dataset/domain | name | description. Group them into 8 to 14 artifact types so that artifacts of the same kind share a type, "
              "for example 'generation prompt echoed in the AI text', 'scraped forum or site boilerplate', 'markup or HTML remnants', 'tokenization or whitespace formatting', 'assistant sign-offs and disclaimers'. "
              "Every id must appear in exactly one type. Reply with JSON only, in the form {\"types\": [{\"name\": \"...\", \"ids\": [1, 2]}]}.\n\n" + lines)
    r = client.chat.completions.create(model="judge", messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=3000,
                                       extra_body={"chat_template_kwargs": {"enable_thinking": False}}).choices[0].message.content
    types = json.loads(re.search(r"\{.*\}", r, re.S).group(0))["types"]
    fam = {}
    for t in types:
        for i in t["ids"]:
            fam.setdefault(int(i), t["name"])
    missing = [i for i in c.index if i not in fam]
    for i in missing:
        fam[i] = "Other"
    c["family"] = pd.Series(fam)
    c.to_parquet(f"{W}/artifact_clusters{SETSUF}.parquet")
    a = pd.read_parquet(f"{W}/artifacts_A_clustered{SETSUF}.parquet")
    a["family"] = a.cluster_canonical.map(c.family)
    a.to_parquet(f"{W}/artifacts_A_clustered{SETSUF}.parquet")
    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    print("unassigned by the judge:", len(missing))
    print(c.groupby("family").agg(clusters=("name", "size"), concepts=("n_concepts", "sum"), strata=("stratum", "nunique")).sort_values("concepts", ascending=False).to_string())


if __name__ == "__main__":
    {"name": name_clusters, "families": families}.get(sys.argv[1] if sys.argv[1:] else "", main)()
