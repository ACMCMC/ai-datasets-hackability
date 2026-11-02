import glob

import numpy as np
import pandas as pd

from hackability.data import CFG

W, A = CFG["work_dir"], CFG["detector_analysis"]
rng = np.random.default_rng(CFG["seed"])


def reliance(d, sign, sd):
    """Sign-adjusted score change on artifact documents, in stratum-score SDs: positive = removing the artifact moved the document
    away from its true class more than deleting the same amount of random text did (i.e. the detector leaned on the artifact)."""
    return sign * ((d.orig - d.clean) - (d.orig - d.random)) / sd


def main(tag):
    suf = f"_{tag}" if tag else ""
    ev = pd.read_parquet(f"{W}/eval_sets{suf}.parquet", columns=["doc", "stratum", "label", "hit"])
    rows = []
    for det in sorted({p.split("/")[-1].rsplit("_", 1)[0] for p in glob.glob(f"{W}/scores{suf}/*.parquet")}):
        s = pd.concat(pd.read_parquet(p) for p in glob.glob(f"{W}/scores{suf}/{det}_*.parquet"))
        p = s.pivot(index="doc", columns="cond", values="score").reindex(ev.doc)
        d = ev.set_index("doc").join(p)
        for stratum, g in d.groupby("stratum"):
            sd = g.orig.std()
            h = g[g.hit & g.random.notna()]
            for cls in (0, 1):
                x = h[h.label == cls]
                if len(x) < 30:
                    continue
                # AI documents: removal lowering the AI score counts as positive; human documents: removal raising it
                r = reliance(x, 1 if cls == 1 else -1, sd).to_numpy()
                b = [r[rng.integers(len(r), size=len(r))].mean() for _ in range(A["n_boot"])]
                rows.append({"detector": det, "stratum": stratum, "label": cls, "n": len(x), "reliance": r.mean(),
                             "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
    out = pd.DataFrame(rows)
    out.to_parquet(f"{W}/detector_shift{suf}.parquet")
    pd.set_option("display.width", 220)
    print(out.groupby("detector").agg(pairs=("n", "size"), mean=("reliance", "mean"), n_sig=("lo", lambda x: int((x > 0.1).sum()))).round(3))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "")
