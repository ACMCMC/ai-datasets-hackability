import glob

import numpy as np
import pandas as pd

from hackability.data import CFG
from hackability.detector_analysis import auc
from hackability.finetune_analysis import tpr

W, A = CFG["work_dir"], CFG["detector_analysis"]
HOLD = ["detectrl", "m4", "raid", "mage"]


def main():
    """Leave-one-dataset-out. RoBERTa-base trained on the train documents of every dataset but one, with the text as is (orig) or with the artifact evidence deleted (clean), is scored on the test documents of
    the dataset that was left out. Artifacts are specific to a dataset by definition, so the model trained on cleaned text should not be worse on an unseen dataset and the model trained on the original text
    may have been misled by shortcuts that do not transfer."""
    ev = pd.read_parquet(f"{W}/eval_sets.parquet", columns=["doc", "stratum", "label", "dataset"]).set_index("doc")
    rng = np.random.default_rng(CFG["seed"])
    rows = []
    for ho in HOLD:
        g = ev[ev.dataset == ho]
        S = {}
        for v in ("orig", "clean", "random"):
            fs = glob.glob(f"{W}/scores/ftv-{v}_no_{ho}-s*_*.parquet")
            if not fs:
                continue
            s = pd.concat(pd.read_parquet(p) for p in fs)
            S[v] = s[s.cond == "orig"].set_index("doc").score.reindex(g.index).to_numpy()
        if "orig" not in S or "clean" not in S:
            continue
        y = g.label.to_numpy()
        def stat(i):
            r = {}
            for v, sc in S.items():
                r[f"{v}|auc"] = auc(y[i], sc[i])
                r[f"{v}|tpr"] = tpr(y[i], sc[i])
            return r
        idx = np.arange(len(g))
        point = stat(idx)
        boots = pd.DataFrame([stat(rng.integers(len(g), size=len(g))) for _ in range(A["n_boot"])])
        for m in ("auc", "tpr"):
            for v in S:
                rows.append({"held_out": ho, "trained": v, "metric": m, "value": point[f"{v}|{m}"], "lo": boots[f"{v}|{m}"].quantile(0.025), "hi": boots[f"{v}|{m}"].quantile(0.975), "n": len(g)})
            d = boots[f"clean|{m}"] - boots[f"orig|{m}"]
            rows.append({"held_out": ho, "trained": "clean minus orig", "metric": m, "value": point[f"clean|{m}"] - point[f"orig|{m}"], "lo": d.quantile(0.025), "hi": d.quantile(0.975), "n": len(g)})
    out = pd.DataFrame(rows)
    out.to_parquet(f"{W}/lodo.parquet")
    pd.set_option("display.width", 200)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
