"""Part A, first versus second-look artifact set, per dataset and stratum: concepts, clusters, share of test documents carrying an artifact, and the AUROC reachable from artifact presence alone."""
import numpy as np
import pandas as pd

from hackability.data import CFG

W = CFG["work_dir"]


def main():
    out = []
    cs1, cs2 = (pd.read_csv(f"{W}/contaminated_share{s}.csv") for s in ("_first", ""))
    au1, au2 = (pd.read_csv(f"{W}/artifact_auroc{s}.csv") for s in ("_first", ""))
    k1, k2 = (pd.read_parquet(f"{W}/artifact_clusters{s}.parquet") for s in ("_first", ""))
    r1, r2 = (pd.read_parquet(f"{W}/artifacts_A{s}.parquet") for s in ("_first", ""))
    ds = sorted(set(cs1.dataset))
    rows = []
    for d in ds:
        g1, g2 = (cs[cs.dataset == d] for cs in (cs1, cs2))
        w1, w2 = (g.groupby("class").apply(lambda x: x.contaminated.sum() / x.n.sum(), include_groups=False) for g in (g1, g2))
        rows.append({"dataset": d, "concepts_first": int((r1.top_stratum.str.split("/").str[0] == d).sum()), "concepts_second": int((r2.top_stratum.str.split("/").str[0] == d).sum()),
                     "clusters_first": int((k1.stratum.str.split("/").str[0] == d).sum()), "clusters_second": int((k2.stratum.str.split("/").str[0] == d).sum()),
                     "replicating_first": int(k1[k1.stratum.str.split("/").str[0] == d].replicates.sum()), "replicating_second": int(k2[k2.stratum.str.split("/").str[0] == d].replicates.sum()),
                     "contam_human_first": w1.get("human", np.nan), "contam_human_second": w2.get("human", np.nan), "contam_AI_first": w1.get("AI", np.nan), "contam_AI_second": w2.get("AI", np.nan)})
    t = pd.DataFrame(rows).set_index("dataset")
    s = au1.merge(au2, on=["stratum", "dataset"], suffixes=("_first", "_second"))
    t["max_stratum_auroc_first"] = s.groupby("dataset").auroc_first.max()
    t["max_stratum_auroc_second"] = s.groupby("dataset").auroc_second.max()
    t.to_csv(f"{W}/compare_looks.csv")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())
    print("totals:", t[["concepts_first", "concepts_second", "clusters_first", "clusters_second", "replicating_first", "replicating_second"]].sum().to_dict())
    print("strata with an artifact cluster: first", int((au1.n_clusters > 0).sum()), "second", int((au2.n_clusters > 0).sum()), "of", len(au1))
    print("strata with test AUROC from artifacts >= 0.6: first", int((au1.auroc >= 0.6).sum()), "second", int((au2.auroc >= 0.6).sum()))


def figure():
    import os
    from hackability.plots import AQUA, DEEP, GREY, plt, save
    cs1, cs2 = (pd.read_csv(f"{W}/contaminated_share{s}.csv") for s in ("_first", ""))
    m = cs1.merge(cs2, on=["stratum", "dataset", "class", "n"], suffixes=("_first", "_second"))
    changed = m[(m.share_second - m.share_first).abs() >= 0.03].stratum.unique()
    order = sorted(changed, key=lambda s: (s.split("/")[0], -m[m.stratum == s].share_second.max()))
    fig, ax = plt.subplots(figsize=(3.6, 0.13 * len(order) + 1.0))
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
            r = m[(m.stratum == s) & (m["class"] == nm)].iloc[0]
            ax.plot([r.share_first, r.share_second], [y + off] * 2, color=c, lw=0.8, alpha=0.6)
            ax.plot(r.share_first, y + off, "o", mfc="white", mec=c, ms=2.8, mew=0.7)
            ax.plot(r.share_second, y + off, "o", color=c, ms=2.8)
        ticks.append(y)
        labs.append(s.split("/", 1)[1])
        y += 1
    ax.set_yticks(ticks, labs, fontsize=5.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of test documents with an artifact")
    ax.plot([], [], "o", color=DEEP, ms=3, label="human")
    ax.plot([], [], "o", color=AQUA, ms=3, label="AI")
    ax.plot([], [], "o", mfc="white", mec=GREY, ms=3, label="first look")
    ax.plot([], [], "o", color=GREY, ms=3, label="with second look")
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    save(fig, "contaminated_share_first_vs_second_look",
         "Share of held-out test documents with at least one artifact, per stratum and class, for the first artifact set (open dots) and the set that adds the concepts admitted by the second look (filled dots, same rules "
         "otherwise). Only strata where the share changes by at least 3 percentage points for one class are shown. Human documents dark blue, AI documents aqua. Shares are counts of test documents, no sampling "
         "beyond the test split, so no interval is drawn.\n" + m[m.stratum.isin(order)][["stratum", "class", "n", "share_first", "share_second"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    figure()
