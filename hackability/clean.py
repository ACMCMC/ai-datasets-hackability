"""The cleaned version of the corpus: every occurrence of a shared string the judge tagged as an artifact is removed from the documents of the stratum (dataset and domain) it was found in, in all splits and all documents.
Where the removal would glue two words together a single space stays. Writes the cleaned corpus (same rows and columns as samples.parquet, text replaced, plus the number of removed occurrences) and one row per removed string with how many human and AI documents it changed.
Strings of the groups the judge's two passes disagreed on, and all DetectorScope features, are not removed here (the features need the model's token activations, see the README)."""
import json
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from hackability.data import CFG
from hackability.skew import strata_of

W = CFG["work_dir"]
OUT = f"{W}/cleaned"
G = {}


def strip(pattern, text):
    n = [0]

    def sub(m):
        n[0] += 1
        a, b = m.start(), m.end()
        return " " if a > 0 and b < len(text) and not text[a - 1].isspace() and not text[b].isspace() else ""
    return pattern.sub(sub, text), n[0]


def one(stratum):
    strings = G["art"][G["art"].stratum == stratum].string.tolist()
    strings = sorted(set(strings), key=len, reverse=True)
    idx = np.flatnonzero(G["strata"] == stratum)
    pat = re.compile("|".join(re.escape(s) for s in strings))
    texts, counts = [], []
    for i in idx:
        t, n = strip(pat, G["text"][i])
        texts.append(t)
        counts.append(n)
    per = []
    for s in strings:  # documents of the stratum that contained each string originally
        has = np.array([s in G["text"][i] for i in idx])
        per.append({"stratum": stratum, "string": s, "docs": int(has.sum()), "human": int((has & (G["label"][idx] == 0)).sum()), "ai": int((has & (G["label"][idx] == 1)).sum())})
    return idx, texts, counts, per


def main():
    df = pd.read_parquet(f"{W}/samples.parquet")
    g = pd.read_pickle(f"{W}/substr_groups.pkl")
    g["tag"] = json.load(open(f"{W}/substr_tags.json"))["tag"]
    G.update(art=g[g.tag == "artifact"], strata=strata_of(df).astype(str).to_numpy(), text=df.text.tolist(), label=df.label.to_numpy())
    jobs = sorted(G["art"].stratum.unique())
    clean, removed, per = df.text.tolist(), np.zeros(len(df), dtype=np.int32), []
    with Pool(min(len(jobs), 64)) as pool:
        for idx, texts, counts, p in pool.imap_unordered(one, jobs):
            for i, t, n in zip(idx, texts, counts):
                clean[i], removed[i] = t, n
            per += p
    os.makedirs(OUT, exist_ok=True)
    out = df.assign(text=clean, n_removed=removed)
    out.to_parquet(f"{OUT}/corpus_clean.parquet")
    pd.DataFrame(per).to_parquet(f"{OUT}/removed_strings.parquet")
    ch = removed > 0
    print(len(df), "documents;", int(ch.sum()), "changed;", int(removed.sum()), "occurrences removed;", len(G["art"]), "strings in", len(jobs), "strata")
    print(df.assign(changed=ch).groupby("label").changed.mean().round(4).to_string())


if __name__ == "__main__":
    main()
