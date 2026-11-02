import numpy as np
import pandas as pd
import torch

from hackability.concepts import strata_of
from hackability.data import CFG, SETSUF
from hackability.plots import AQUA, DEEP, plt, save, wilson
from hackability.split import load as load_split

W = CFG["work_dir"]


def table():
    """Share of test documents, per dataset/domain stratum and class, in which at least one artifact concept of that stratum fires (a document 'contaminated' by an artifact)."""
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st, sp, y = strata_of(docs).astype(str).to_numpy(), load_split(), docs.label.to_numpy()
    a = pd.read_parquet(f"{W}/artifacts_A{SETSUF}.parquet")
    fired = (torch.load(f"{W}/activations.pt", weights_only=False)["pooled"] > 0).numpy()
    rows = []
    for s in sorted(set(st)):
        cs = a.index[a.top_stratum == s].to_numpy()
        for lab, nm in ((0, "human"), (1, "AI")):
            m = (st == s) & (sp == 2) & (y == lab)
            n = int(m.sum())
            k = int((fired[m][:, cs].any(1)).sum()) if len(cs) and n else 0
            lo, hi = wilson(k, n) if n else (np.nan, np.nan)
            rows.append({"stratum": s, "dataset": s.split("/")[0], "class": nm, "n": n, "contaminated": k, "share": k / n if n else np.nan, "lo": lo, "hi": hi, "n_concepts": len(cs)})
    return pd.DataFrame(rows)


def main():
    t = table()
    t.to_csv(f"{W}/contaminated_share{SETSUF}.csv", index=False)
    if SETSUF:  # the first set is only compared with the final one; its figure is not drawn
        return
    strata = t.groupby("stratum").share.max().reset_index()
    order = sorted(set(t.stratum), key=lambda s: (s.split("/")[0], -t[t.stratum == s].share.max()))
    fig, ax = plt.subplots(figsize=(3.6, 0.115 * len(order) + 1.2))
    y, ticks, labs, prev = 0.0, [], [], None
    for s in order:
        d = s.split("/")[0]
        if d != prev:
            if prev is not None:
                y += 0.8
            ax.text(-0.02, y - 0.1, d, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6, fontweight="bold")
            y += 0.7
            prev = d
        for nm, c, off in (("human", DEEP, -0.17), ("AI", AQUA, 0.17)):
            r = t[(t.stratum == s) & (t["class"] == nm)].iloc[0]
            ax.errorbar(r.share, y + off, xerr=[[max(r.share - r.lo, 0)], [max(r.hi - r.share, 0)]], fmt="o", color=c, ms=2.6, elinewidth=0.6, capsize=0)
        ticks.append(y)
        labs.append(s.split("/", 1)[1])
        y += 1
    ax.set_yticks(ticks, labs, fontsize=5.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of test documents with an artifact")
    ax.errorbar([], [], fmt="o", color=DEEP, ms=3, label="human")
    ax.errorbar([], [], fmt="o", color=AQUA, ms=3, label="AI")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    save(fig, "contaminated_share_by_stratum",
         "Share of the held-out test documents of each dataset/domain stratum in which at least one artifact concept of that stratum fires (the document is 'contaminated'), separately for human (dark blue) and "
         "AI (aqua) documents. Artifact concepts are the Part A concepts (|AI share - base rate| >= 0.25 inside the stratum, not shared with other strata, judged template or format), selected on validation "
         "documents with the SAE trained on train documents only; strata without any artifact concept show 0. Dots: observed share; bars: 95% Wilson score intervals. Rows are grouped by dataset and sorted by the "
         "larger of the two shares.\n" + t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
