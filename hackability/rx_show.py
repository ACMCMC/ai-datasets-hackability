import glob
import json
import sys

import numpy as np
import pandas as pd

import regex

from hackability.data import CFG
from hackability.rx_write import Data, select

K = CFG["contamination"]

W = CFG["work_dir"]


def load(src="rx_runs"):
    if src.endswith(".parquet"):
        return pd.read_parquet(f"{W}/{src}")
    return pd.DataFrame([r for d in src.split(",") for f in glob.glob(f"{W}/{d}/*.json") for r in json.load(open(f))])  # several run directories may be combined


def best(o):
    return select(o, by=("cluster",)).set_index("cluster")


def main(ids, src="rx_runs"):
    o, D = load(src), Data()
    b = best(o)
    print(len(b), "clusters with a pattern; val skew >=", K["min_skew"], ":", int((b.val_skew >= K["min_skew"]).sum()), "; test skew >=", K["min_skew"], ":", int((b.test_skew >= K["min_skew"]).sum()))
    rng = np.random.default_rng(0)
    for cid in ids:
        r, c = b.loc[cid], D.cl.loc[cid]
        p = regex.compile(r.pattern)
        print(f"\n=== cluster {cid} | {c.stratum} | {c['name']} | variant {r.variant} round {r['round']} | val skew {r.val_skew:.2f} ({r.val_n_match_docs:.0f} docs) | test skew {r.test_skew:.2f} ({r.test_n_match_docs:.0f} docs)")
        print("PATTERN:", r.pattern)
        idx = D.docs_of(cid, 2)
        h = D.hits[(D.hits.cluster == cid) & (D.hits.split == 2)]
        byd = {d: g[["c0", "c1"]].to_numpy() for d, g in h.groupby("doc")}
        tp, fp, fn = [], [], []
        for d in idx:
            t = D.docs.text.iat[d]
            ms = [(m.start(), m.end()) for m in p.finditer(t, timeout=1)][:20]
            cells = byd.get(d, np.zeros((0, 2), int))
            for a, e in ms:
                (tp if any(a < c1 and e > c0 for c0, c1 in cells) else fp).append((d, a, e))
            for c0, c1 in cells:
                if not any(a < c1 and e > c0 for a, e in ms):
                    fn.append((d, c0, c1))
        for name, L, k in (("MATCH, in a document where the artifact fires", tp, 2), ("MATCH, in a document where it does not fire", fp, 1), ("firing window the pattern MISSES", fn, 2)):
            print(f"-- {name} ({len(L)} on test)")
            for d, a, e in [L[i] for i in rng.choice(len(L), min(k, len(L)), replace=False)] if L else []:
                t = D.docs.text.iat[d]
                print("   ", repr(t[max(0, a - 40):a]) + " [[" + repr(t[a:e])[1:-1][:200] + "]] " + repr(t[e:e + 40]))
    return b


if __name__ == "__main__":
    main([int(x) for x in sys.argv[2:]], sys.argv[1])
