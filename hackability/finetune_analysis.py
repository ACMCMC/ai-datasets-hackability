import glob

import numpy as np
import pandas as pd

from hackability.data import CFG, SUF
from hackability.detector_analysis import auc, conditions, load_eval
from hackability.plots import AQUA, DEEP, GREY, plt, save

W, A = CFG["work_dir"], CFG["detector_analysis"]
FPR = 0.01
PAIRS = {"d_clean_vs_random": ("clean", "random_span"), "d_filtered_vs_random": ("filtered", "random_filtered"), "d_clean": ("clean", "orig")}


def tpr(y, s, fpr=FPR):
    """True-positive rate at the threshold that lets `fpr` of the human documents through."""
    neg, pos = s[y == 0], s[y == 1]
    return float((pos > np.quantile(neg, 1 - fpr)).mean()) if len(neg) and len(pos) else np.nan


def metric(kind, y, v, m, i):
    f = auc if kind == "auc" else tpr
    m = m[None] if m.ndim == 1 else m
    return np.nanmean([f(y[i][r[i]], v[i][r[i]]) for r in m])


def load_scores(ev):
    seeds = sorted({p.split("/")[-1].rsplit("_", 1)[0] for p in glob.glob(f"{W}/scores{SUF}/ft-s*_*.parquet")})
    out = {}
    for d in seeds:
        s = pd.concat(pd.read_parquet(p) for p in glob.glob(f"{W}/scores{SUF}/{d}_*.parquet"))
        out[d] = ev.join(s.pivot(index="doc", columns="cond", values="score").reindex(ev.index))
    return out


def main():
    ev = load_eval()  # same exclusions as the other detectors
    runs = load_scores(ev)
    seeds = list(runs)
    print("seeds", seeds, "documents", len(ev), flush=True)
    rng = np.random.default_rng(CFG["seed"])
    rows = []
    for stratum, idx in ev.groupby("stratum").indices.items():
        conds = []
        for d in seeds:
            g = runs[d].iloc[idx]
            y, c = conditions(g.assign(clean=g.get("clean"), random=g.get("random")), np.random.default_rng(CFG["seed"]))  # same random-filter draw for every seed
            conds.append(c)
        point = {(k, c): np.mean([metric(k, y, v, m, np.arange(len(y))) for cc in conds for v, m in [cc[c]]]) for k in ("auc", "tpr") for c in conds[0]}
        boots = {key: [] for key in point}
        for _ in range(A["n_boot"]):
            i = rng.integers(len(y), size=len(y))
            for key in point:
                boots[key].append(np.mean([metric(key[0], y, *cc[key[1]], i) for cc in conds]))
        b = {k: np.array(v) for k, v in boots.items()}
        r = {"stratum": stratum, "n": len(y), "n_hit": int(ev.hit.iloc[idx].sum()), "n_seeds": len(seeds)}
        for (k, c), v in point.items():
            r[f"{k}_{c}"] = v
            r[f"{k}_{c}_lo"], r[f"{k}_{c}_hi"] = np.nanpercentile(b[(k, c)], [2.5, 97.5])
        for k in ("auc", "tpr"):
            for name, (x, z) in PAIRS.items():
                delta = b[(k, x)] - b[(k, z)]
                r[f"{k}_{name}"] = point[(k, x)] - point[(k, z)]
                r[f"{k}_{name}_lo"], r[f"{k}_{name}_hi"] = np.nanpercentile(delta, [2.5, 97.5])
        for si, d in enumerate(seeds):  # seed-level point estimates, to show how stable the learned shortcut is
            for k in ("auc", "tpr"):
                r[f"{k}_d_clean_vs_random_{d}"] = metric(k, y, *conds[si]["clean"], np.arange(len(y))) - metric(k, y, *conds[si]["random_span"], np.arange(len(y)))
        rows.append(r)
    out = pd.DataFrame(rows).set_index("stratum")
    out.to_parquet(f"{W}/ft_results{SUF}.parquet")

    # pooled operating point: one threshold at 1% FPR on the original human documents of all strata, then the same threshold on cleaned and random-span texts
    y = ev.label.to_numpy()
    pooled = {}
    for c in ("orig", "clean", "random_span"):
        pooled[c] = [np.where(ev.hit.to_numpy(), runs[d]["clean" if c == "clean" else "random" if c == "random_span" else "orig"], runs[d].orig) for d in seeds]
    thr = [np.quantile(pooled["orig"][si][y == 0], 1 - FPR) for si in range(len(seeds))]

    def rates(c, i):
        return (np.mean([(pooled[c][si][i][y[i] == 1] > thr[si]).mean() for si in range(len(seeds))]), np.mean([(pooled[c][si][i][y[i] == 0] > thr[si]).mean() for si in range(len(seeds))]))
    pr = {c: rates(c, np.arange(len(y))) for c in pooled}
    pb = {c: np.array([rates(c, rng.integers(len(y), size=len(y))) for _ in range(A["n_boot"])]) for c in pooled}
    prow = []
    for c in pooled:
        prow.append({"condition": c, "tpr": pr[c][0], "tpr_lo": np.percentile(pb[c][:, 0], 2.5), "tpr_hi": np.percentile(pb[c][:, 0], 97.5),
                     "fpr": pr[c][1], "fpr_lo": np.percentile(pb[c][:, 1], 2.5), "fpr_hi": np.percentile(pb[c][:, 1], 97.5)})
    for k, j in (("tpr", 0), ("fpr", 1)):
        dd = pb["clean"][:, j] - pb["random_span"][:, j]
        prow.append({"condition": f"clean minus random_span ({k})", k: pr["clean"][j] - pr["random_span"][j], f"{k}_lo": np.percentile(dd, 2.5), f"{k}_hi": np.percentile(dd, 97.5)})
    pool = pd.DataFrame(prow)
    pool.to_parquet(f"{W}/ft_pooled{SUF}.parquet")
    pd.set_option("display.width", 220)
    print(pool.round(4).to_string())
    cols = ["n_hit", "auc_orig", "auc_clean", "auc_random_span", "auc_d_clean_vs_random", "auc_d_clean_vs_random_lo", "auc_d_clean_vs_random_hi", "tpr_orig", "tpr_clean", "tpr_random_span",
            "tpr_d_clean_vs_random", "tpr_d_clean_vs_random_lo", "tpr_d_clean_vs_random_hi"]
    print(out[cols].round(3).to_string())
    edited(ev, runs, seeds, thr)
    if not SUF:  # one curated figure set, for the main protocol; the other protocols are compared in finetune_plots
        plots(out, pool, seeds)


def edited(ev, runs, seeds, thr):
    """Only the documents that were edited, by label. Whole-stratum metrics are diluted by the unedited documents (and capped by a ceiling); here the quantity is how far the model's
    logit margin moves when the artifact is deleted versus when random runs are deleted, and how many documents cross the fixed 1%-FPR threshold."""
    rng = np.random.default_rng(CFG["seed"])
    h = ev.hit.to_numpy()
    y, st = ev.label.to_numpy()[h], ev.stratum.to_numpy()[h]
    M = {c: np.stack([runs[d][c].to_numpy()[h] for d in seeds]) for c in ("orig", "clean", "random")}  # seeds x edited docs
    T = np.array(thr)[:, None]

    def stat(idx):
        r = {}
        for lab, nm in ((0, "human"), (1, "ai")):
            m = idx[y[idx] == lab]
            for c in M:
                r[f"flag_{nm}_{c}"] = (M[c][:, m] > T).mean()
            r[f"shift_{nm}_clean"] = (M["clean"][:, m] - M["orig"][:, m]).mean()
            r[f"shift_{nm}_random"] = (M["random"][:, m] - M["orig"][:, m]).mean()
            r[f"shift_{nm}_diff"] = r[f"shift_{nm}_clean"] - r[f"shift_{nm}_random"]
            r[f"flag_{nm}_diff"] = r[f"flag_{nm}_clean"] - r[f"flag_{nm}_random"]
        return r
    rows = []
    for name, sel in [("all strata", np.arange(len(y)))] + [(k, np.flatnonzero(st == k)) for k in sorted(set(st))]:
        if len(sel) < 20:
            continue
        pt = stat(sel)
        bs = pd.DataFrame([stat(sel[rng.integers(len(sel), size=len(sel))]) for _ in range(A["n_boot"])])
        r = {"stratum": name, "n_edited": len(sel), "n_human": int((y[sel] == 0).sum()), "n_ai": int((y[sel] == 1).sum())}
        for k, v in pt.items():
            r[k], r[k + "_lo"], r[k + "_hi"] = v, bs[k].quantile(0.025), bs[k].quantile(0.975)
        rows.append(r)
    out = pd.DataFrame(rows).set_index("stratum")
    out.to_parquet(f"{W}/ft_edited{SUF}.parquet")
    pd.set_option("display.width", 220)
    cols = ["n_human", "n_ai", "flag_human_orig", "flag_human_clean", "flag_human_random", "flag_ai_orig", "flag_ai_clean", "flag_ai_random", "shift_human_diff", "shift_ai_diff"]
    print(out[cols].round(3).to_string())
    if SUF:
        return
    a = out.loc["all strata"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(2)
    for k, (c, lab, col) in enumerate((("orig", "original", GREY), ("clean", "artifact removed", DEEP), ("random", "random removed", AQUA))):
        v = [a[f"flag_{n}_{c}"] for n in ("human", "ai")]
        ax.bar(x + (k - 1) * 0.26, v, width=0.24, color=col, label=lab)
        ax.errorbar(x + (k - 1) * 0.26, v, yerr=[[a[f"flag_{n}_{c}"] - a[f"flag_{n}_{c}_lo"] for n in ("human", "ai")], [a[f"flag_{n}_{c}_hi"] - a[f"flag_{n}_{c}"] for n in ("human", "ai")]],
                    fmt="none", ecolor="black", elinewidth=0.6)
    ax.set_xticks(x, ["human documents", "AI documents"])
    ax.set_ylabel("flagged as AI at the 1% FPR threshold")
    ax.legend(frameon=False, fontsize=6)
    save(fig, f"finetune_edited_flag_rate{SUF}", "Share of the edited test documents that the fine-tuned model flags as AI, at one threshold per seed set so that 1% of the original human test documents of all artifact strata are flagged. "
         "Only documents in which the artifact evidence was deleted are included (the same documents are also given the random deletion). Bars: original, artifact removed, random runs removed; mean over 3 seeds; "
         "error bars are 95% percentile bootstrap intervals over edited documents (300 resamples). Human documents flagged more after artifact removal means the artifact was a cue for human; AI documents flagged less means it was a cue for AI.\n" + out.loc[["all strata"], cols].round(4).to_string())
    for nm in ("ai",):
        d = out.drop(index="all strata").dropna(subset=[f"shift_{nm}_diff"]).sort_values(f"shift_{nm}_diff")
        d = d[d[f"n_{nm}"] >= 20]
        fig, ax = plt.subplots(figsize=(3.4, 4.4))
        y_ = np.arange(len(d))
        v = d[f"shift_{nm}_diff"]
        sig = (d[f"shift_{nm}_diff_hi"] < 0) | (d[f"shift_{nm}_diff_lo"] > 0)
        ax.errorbar(v, y_, xerr=[v - d[f"shift_{nm}_diff_lo"], d[f"shift_{nm}_diff_hi"] - v], fmt="none", ecolor=GREY, elinewidth=0.6)
        ax.scatter(v[sig], y_[sig.to_numpy()], s=9, color=DEEP, zorder=3)
        ax.scatter(v[~sig], y_[(~sig).to_numpy()], s=9, color=AQUA, zorder=3)
        ax.axvline(0, color=GREY, lw=0.5)
        ax.set_yticks(y_, d.index, fontsize=5.5)
        ax.set_xlabel(f"logit margin shift, artifact minus random ({'human' if nm == 'human' else 'AI'} docs)")
        save(fig, f"finetune_edited_shift_{nm}{SUF}", f"For the edited {'human' if nm == 'human' else 'AI'} test documents of each stratum, the change in the fine-tuned model's logit margin (AI minus human logit, mean over 3 seeds) when the artifact text is "
             "deleted, minus the change when the same number and lengths of random contiguous runs are deleted. Positive means the artifact removal pushed the model toward AI. Strata with at least 20 such documents. "
             "Dark dots: the 95% interval excludes 0. Error bars: 95% percentile bootstrap intervals over documents (300 resamples).\n" + d[[f"n_{nm}", f"shift_{nm}_diff", f"shift_{nm}_diff_lo", f"shift_{nm}_diff_hi"]].round(3).to_string())


def forest(out, kind, name, label, text):
    d = out.sort_values(f"{kind}_d_clean_vs_random")
    fig, ax = plt.subplots(figsize=(3.4, 4.6))
    y = np.arange(len(d))
    sig = (d[f"{kind}_d_clean_vs_random_hi"] < 0) | (d[f"{kind}_d_clean_vs_random_lo"] > 0)
    ax.errorbar(d[f"{kind}_d_clean_vs_random"], y, xerr=[d[f"{kind}_d_clean_vs_random"] - d[f"{kind}_d_clean_vs_random_lo"], d[f"{kind}_d_clean_vs_random_hi"] - d[f"{kind}_d_clean_vs_random"]],
                fmt="none", ecolor=GREY, elinewidth=0.6)
    ax.scatter(d[f"{kind}_d_clean_vs_random"][sig], y[sig.to_numpy()], s=9, color=DEEP, zorder=3)
    ax.scatter(d[f"{kind}_d_clean_vs_random"][~sig], y[(~sig).to_numpy()], s=9, color=AQUA, zorder=3)
    ax.axvline(0, color=GREY, lw=0.5)
    ax.set_yticks(y, d.index, fontsize=5.5)
    ax.set_xlabel(label)
    save(fig, name, text + "\n" + d[[f"{kind}_orig", f"{kind}_clean", f"{kind}_random_span", f"{kind}_d_clean_vs_random", f"{kind}_d_clean_vs_random_lo", f"{kind}_d_clean_vs_random_hi"]].round(4).to_string())


def plots(out, pool, seeds):
    base = ("A RoBERTa-base fine-tuned on the train split only (mean over {n} seeds, epoch chosen on val) is evaluated on held-out test documents. For each stratum, the change in {m} when "
            "the artifact text is deleted, minus the change when the same number of random cells is deleted from the same documents (concept-span cleaning, matched random control). "
            "Dark dots: the 95% interval excludes 0; light dots: it does not. Error bars: 95% percentile intervals from a paired bootstrap over documents (300 resamples; the same resample is "
            "used for every seed and condition). Negative means the artifact carried signal the model learned. ").format(n=len(seeds), m="{m}")
    forest(out, "auc", "finetune_auroc_clean_vs_random", "AUROC change, artifact minus random removal", base.format(m="AUROC"))


if __name__ == "__main__":
    main()
