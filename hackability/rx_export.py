import json
import sys

import numpy as np
import pandas as pd

import regex

from hackability.data import CFG
from hackability.rx_show import best, load
from hackability.rx_write import Data

W = CFG["work_dir"]
MIN_SKEW = CFG["contamination"]["min_skew"]  # a cluster "has a regex" when the pattern chosen on train/val has a skew of at least the artifact threshold on val; the test numbers are reported next to it, not used to decide
KEYS = ("skew", "ai_matched", "match_share", "doc_recall", "n_match_docs")


def snip(t, a, b, ctx=60):
    return [t[max(0, a - ctx):a], t[a:b][:300], t[b:b + ctx]]


def examples(D, cid, pat, rng, k=(3, 3, 2)):
    """Test-set examples for one pattern: matches in documents where the artifact fires, matches in documents where it does not, and firing windows the pattern misses."""
    p = regex.compile(pat)
    idx = D.docs_of(cid, 2)
    h = D.hits[(D.hits.cluster == cid) & (D.hits.split == 2)]
    byd = {d: g[["c0", "c1"]].to_numpy() for d, g in h.groupby("doc")}
    tp, fp, fn = [], [], []
    for d in idx:
        t = D.docs.text.iat[d]
        try:
            ms = [(m.start(), m.end()) for m in p.finditer(t, timeout=1) if m.end() > m.start()][:20]
        except TimeoutError:
            return None
        cells = byd.get(d, np.zeros((0, 2), int))
        for a, e in ms[:3]:
            (tp if len(cells) else fp).append((d, a, e))
        for c0, c1 in cells:
            if not any(a < c1 and e > c0 for a, e in ms):
                fn.append((d, c0, c1))
    out = {}
    for name, L, n in zip(("match", "outside", "missed"), (tp, fp, fn), k):
        pick = [L[i] for i in rng.choice(len(L), min(n, len(L)), replace=False)] if L else []
        out[name] = [snip(D.docs.text.iat[d], a, b) for d, a, b in pick]
        out["n_" + name] = len(L)
    return out


def main(src="rx_runs"):
    o, D = load(src), Data()
    b = best(o)
    rng = np.random.default_rng(0)
    rows, js = [], []
    for cid, c in D.cl.iterrows():
        r = b.loc[cid] if cid in b.index else None
        row = {"cluster": int(cid), "stratum": c.stratum, "name": c["name"], "has_regex": False}
        e = None
        if r is not None:
            row.update({"pattern": r.pattern, "variant": r.variant, "round": int(r["round"]), "repaired": bool(r.get("repaired", False)),
                        **{f"{s}_{k}": float(r[f"{s}_{k}"]) for s in ("val", "test") for k in (*KEYS, "base", "n_outside_docs", "skew_outside", "cell_recall")}})
            row["has_regex"] = bool(r.val_skew >= MIN_SKEW)
            e = examples(D, cid, r.pattern, rng)
        rows.append(row)
        js.append({"id": int(cid), "has": row["has_regex"], "pattern": row.get("pattern"), "variant": row.get("variant"), "repaired": row.get("repaired", False),
                   "val": [round(row[f"val_{k}"], 3) for k in KEYS] if r is not None else None,
                   "test": [round(row[f"test_{k}"], 3) for k in KEYS] if r is not None and not pd.isna(r.test_skew) else None,
                   "ex": e})
    t = pd.DataFrame(rows)
    t.to_csv(f"{W}/artifact_regexes.csv", index=False)
    t.to_parquet(f"{W}/artifact_regexes.parquet")
    json.dump(js, open(f"{W}/regexes_export.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    print(len(t), "clusters;", int(t.has_regex.sum()), "with a regex (val skew >=", MIN_SKEW, ")")
    print(t.groupby("has_regex")[["test_skew", "test_n_match_docs", "test_doc_recall"]].mean().round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
