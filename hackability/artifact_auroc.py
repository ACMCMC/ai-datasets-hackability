import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from hackability.concepts import strata_of
from hackability.data import CFG, SETSUF
from hackability.plots import DEEP, GREY, plt, save
from hackability.split import load as load_split

W = CFG["work_dir"]
rng = np.random.default_rng(CFG["seed"])


def table(n_boot=500):
    """Per stratum: AUROC on test documents of a detector that uses only the artifacts. Score of a document = sum, over the stratum's artifact clusters that fire in it, of the cluster's AI-share skew
    measured on val documents (positive: AI side, negative: human side). Nothing is fitted on test documents."""
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st, sp, y = strata_of(docs).astype(str).to_numpy(), load_split(), docs.label.to_numpy()
    c = pd.read_parquet(f"{W}/artifact_clusters{SETSUF}.parquet")
    fired = (torch.load(f"{W}/activations.pt", weights_only=False)["pooled"] > 0).numpy()
    rows = []
    for s in sorted(set(st)):
        m = np.flatnonzero((st == s) & (sp == 2))
        cl = c[c.stratum == s]
        score = np.zeros(len(m))
        for cid, r in cl.iterrows():
            cols = json.loads(r.concepts)
            score += fired[m][:, cols].any(1) * (0 if np.isnan(r.skew_val) else r.skew_val)
        yy = y[m]
        a = roc_auc_score(yy, score) if len(set(yy)) == 2 else np.nan
        bs = []
        for _ in range(n_boot):
            i = rng.integers(len(m), size=len(m))
            if len(set(yy[i])) == 2:
                bs.append(roc_auc_score(yy[i], score[i]))
        lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
        rows.append({"stratum": s, "dataset": s.split("/")[0], "n_test": len(m), "n_clusters": len(cl), "auroc": a, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def main():
    t = table()
    t.to_csv(f"{W}/artifact_auroc{SETSUF}.csv", index=False)
    if SETSUF:  # the first set is only compared with the final one; its figure is not drawn
        return
    order = sorted(set(t.stratum), key=lambda s: (s.split("/")[0], -t[t.stratum == s].auroc.iloc[0]))
    fig, ax = plt.subplots(figsize=(3.6, 0.115 * len(order) + 1.0))
    y, ticks, labs, prev = 0.0, [], [], None
    for s in order:
        d = s.split("/")[0]
        if d != prev:
            if prev is not None:
                y += 0.8
            ax.text(-0.02, y - 0.1, d, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6, fontweight="bold")
            y += 0.7
            prev = d
        r = t[t.stratum == s].iloc[0]
        c = DEEP if r.n_clusters else GREY
        ax.errorbar(r.auroc, y, xerr=[[max(r.auroc - r.lo, 0)], [max(r.hi - r.auroc, 0)]], fmt="o", color=c, ms=2.6, elinewidth=0.6, capsize=0)
        ticks.append(y)
        labs.append(s.split("/", 1)[1])
        y += 1
    ax.axvline(0.5, color=GREY, lw=0.5)
    ax.set_yticks(ticks, labs, fontsize=5.2)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1)
    ax.set_xlabel("AUROC using only artifacts")
    ax.errorbar([], [], fmt="o", color=DEEP, ms=3, label="has artifacts")
    ax.errorbar([], [], fmt="o", color=GREY, ms=3, label="no artifact found (constant score)")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    save(fig, "artifact_only_auroc_by_stratum",
         "AUROC for separating human from AI documents in each dataset/domain stratum using only the artifacts, on held-out test documents. Score of a document: sum, over the stratum's canonical artifact clusters "
         "that fire in it, of the cluster's AI-share skew measured on validation documents (positive = AI side, negative = human side); no parameter is fitted on test documents, and documents without any "
         "firing artifact get 0. Strata without an artifact cluster (grey) have a constant score, so their AUROC is 0.5 by construction. Dots: observed AUROC; bars: 95% percentile bootstrap intervals over test "
         "documents (500 resamples). Rows are grouped by dataset and sorted by AUROC.\n" + t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
