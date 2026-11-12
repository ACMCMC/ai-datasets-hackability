"""Ranks the shared-substring candidates (hackability.substr) and groups the best ones into findings, for the explorer. No gate: every candidate gets one score from val only,
    score = (|skew inside| - 1.645 * 0.5 / sqrt(n inside)) - max(0, skew elsewhere)
the one-sided 95% lower bound of the skew inside the dominant dataset and domain, minus the skew in unrelated datasets in the same direction (hackability.concepts.out_skew; none when the string never occurs there).
The best K_STRATUM candidates of every stratum are grouped by the documents they occur in (single linkage: two strings join when at least 90% of the smaller document set is shared, which merges a string with its extensions and sub-strings): one template is one group, represented by its best candidate.
Test numbers are measured but take no part in the score. Written to substr_groups.parquet."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from hackability.concepts import strata_of
from hackability.data import CFG
from hackability.split import load as load_split
from hackability.substr import Index

W = CFG["work_dir"]
K_STRATUM, N_VARIANTS = 150, 8


def score(skew_in, n_in, out_skew):
    return np.abs(skew_in) - 1.645 * 0.5 / np.sqrt(np.maximum(n_in, 1)) - np.maximum(out_skew, 0)


def main():
    c = pd.read_parquet(f"{W}/substr_candidates.parquet")
    z = np.load(f"{W}/substr_counts.npz")
    cats = list(z["strata"])
    c["row"] = np.arange(len(c))
    c["score"] = score(c.skew_val.to_numpy(), c.n_val.to_numpy(), c.out_skew.to_numpy())
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st = strata_of(docs)
    code, label, split = st.cat.codes.to_numpy(), docs.label.to_numpy(), load_split()
    orig = np.flatnonzero(split > 0)  # the indexed documents (val and test, in corpus order) -> corpus row
    icode, ilabel, isplit = code[orig], label[orig], split[orig]
    idx = Index(f"{W}/substr_index")
    groups = []
    for name, g in c.groupby("stratum"):
        top = cats.index(name)
        g = g[g.score > 0].sort_values("score", ascending=False).head(K_STRATUM)
        if g.empty:
            continue
        sets = [idx.docs(s) for s in g.string]
        in_val = [s[(icode[s] == top) & (isplit[s] == 1)] for s in sets]
        if len(g) > 1:
            n = np.array([len(s) for s in in_val], float)
            inter = np.array([[len(np.intersect1d(a, b)) for b in in_val] for a in in_val], float)
            D = 1 - inter / np.maximum(np.minimum(n[:, None], n[None, :]), 1)
            np.fill_diagonal(D, 0)
            lab = fcluster(linkage(squareform(np.clip(D, 0, None), checks=False), "single"), 0.1, "distance")
        else:
            lab = np.array([1])
        n_test_docs = int(((icode == top) & (isplit == 2)).sum())
        for k in np.unique(lab):
            m = np.flatnonzero(lab == k)  # g is sorted by score: the first member is the best
            union = np.unique(np.concatenate([sets[i] for i in m]))
            ut = union[(icode[union] == top) & (isplit[union] == 2)]
            r = g.iloc[m[0]]
            groups.append({"stratum": name, "string": r.string, "row": int(r.row), "score": float(r.score), "n_variants": len(m), "variants": json.dumps(list(g.string.iloc[m[1:1 + N_VARIANTS]])),
                           "n_test_docs": n_test_docs, "union_test_docs": int(len(ut)), "union_test_ai": int(ilabel[ut].sum()), "rep_docs": [int(orig[i]) for i in sets[m[0]][(icode[sets[m[0]]] == top)]]})
        print(name, len(g), "candidates ->", len(np.unique(lab)), "groups", flush=True)
    out = pd.DataFrame(groups).sort_values("score", ascending=False).reset_index(drop=True)
    out.to_pickle(f"{W}/substr_groups.pkl")
    c.drop(columns=["cluster"]).to_parquet(f"{W}/substr_scored.parquet")
    print(len(out), "groups;", out.score.describe().round(3).to_dict())


if __name__ == "__main__":
    main()
