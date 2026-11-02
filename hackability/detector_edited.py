import glob

import numpy as np
import pandas as pd

from hackability.data import CFG, SUF
from hackability.detector_analysis import auc, load_eval
from hackability.detector_by_training import ORDER, status
from hackability.plots import DEEP, GREY, plt, save

W, A = CFG["work_dir"], CFG["detector_analysis"]
FPR = 0.01


def load():
    """Per detector: the score under the original, artifact-removed and random-removed text for the edited documents, oriented so that higher means AI and divided by the detector's
    standard deviation on the original text, so detectors with different score scales are comparable."""
    ev = load_eval()
    h = ev.hit.to_numpy()
    dets = sorted({p.split("/")[-1].rsplit("_", 1)[0] for p in glob.glob(f"{W}/scores{SUF}/*.parquet")} - {p.split("/")[-1].rsplit("_", 1)[0] for p in glob.glob(f"{W}/scores{SUF}/ftv-*.parquet")})
    S, thr = {}, {}
    for d in dets:
        s = pd.concat(pd.read_parquet(p) for p in glob.glob(f"{W}/scores{SUF}/{d}_*.parquet"))
        p = s.pivot(index="doc", columns="cond", values="score").reindex(ev.index)
        o = p.orig.to_numpy()
        ok = ~np.isnan(o)
        sign = 1.0 if auc(ev.label.to_numpy()[ok], o[ok]) >= 0.5 else -1.0  # a few detectors score "human-ness"
        sd = np.nanstd(o)
        S[d] = {c: sign * p[c].to_numpy() / sd for c in ("orig", "clean", "random")}
        thr[d] = np.nanquantile(S[d]["orig"][ev.label.to_numpy() == 0], 1 - FPR)  # 1% FPR on the original human documents of all strata
    return ev, h, dets, S, thr


def wauc(y, s, w):
    """AUROC with document weights (bootstrap multiplicities); ties count half."""
    _, g = np.unique(s, return_inverse=True)
    pos, neg = np.bincount(g, weights=w * (y == 1)), np.bincount(g, weights=w * (y == 0))
    if pos.sum() == 0 or neg.sum() == 0:
        return np.nan
    return float((pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def group_stats(ev, h, dets, S, thr, w, groups):
    """Mean over the detectors of each group of: standardized margin shift on the edited AI / human documents for the artifact removal and for the control, the flagged share, and the AUROC on the edited documents."""
    y = ev.label.to_numpy()
    out = {}
    for g, mask in groups.items():
        per = []
        for d in dets:
            m = mask[d] & h
            ok = m & ~np.isnan(S[d]["orig"]) & ~np.isnan(S[d]["clean"]) & ~np.isnan(S[d]["random"])
            r = {}
            for lab, nm in ((1, "ai"), (0, "human")):
                k = ok & (y == lab)
                ww = w * k
                if ww.sum() == 0:
                    continue
                avg = lambda v: np.nansum(np.where(k, v, 0) * w) / ww.sum()
                for c in ("clean", "random"):
                    r[f"shift_{nm}_{c}"] = avg(S[d][c] - S[d]["orig"])
                    r[f"flag_{nm}_{c}"] = avg((S[d][c] > thr[d]).astype(float))
                r[f"flag_{nm}_orig"] = avg((S[d]["orig"] > thr[d]).astype(float))
                r[f"shift_{nm}_diff"] = r[f"shift_{nm}_clean"] - r[f"shift_{nm}_random"]
                r[f"flag_{nm}_diff"] = r[f"flag_{nm}_clean"] - r[f"flag_{nm}_random"]
            for c in ("orig", "clean", "random"):  # AUROC of the edited documents of both classes under each text
                r[f"auc_{c}"] = wauc(y[ok], S[d][c][ok], w[ok])
            r["auc_diff"] = r["auc_clean"] - r["auc_random"]
            per.append(r)
        out[g] = pd.DataFrame(per).mean().to_dict() if per else {}
    return out


def main():
    ev, h, dets, S, thr = load()
    st = ev.stratum.to_numpy()
    groups = {}
    for g in ORDER:
        m = {d: np.array([status(d, s) == g for s in st]) for d in dets}
        if any(v[h].any() for v in m.values()):
            groups[g] = m
    groups["all detectors, all strata"] = {d: np.ones(len(st), bool) for d in dets}
    for d in dets:
        groups[f"detector: {d}"] = {dd: (np.ones(len(st), bool) if dd == d else np.zeros(len(st), bool)) for dd in dets}
    dets_of = lambda g: [g.split(": ")[1]] if g.startswith("detector: ") else dets
    rng = np.random.default_rng(CFG["seed"])
    n = len(ev)
    point = {g: group_stats(ev, h, dets_of(g), S, thr, np.ones(n), {g: groups[g]})[g] for g in groups}
    boots = {g: [] for g in groups}
    for _ in range(A["n_boot"]):
        w = np.bincount(rng.integers(n, size=n), minlength=n).astype(float)
        for g in groups:
            boots[g].append(group_stats(ev, h, dets_of(g), S, thr, w, {g: groups[g]})[g])
    rows = []
    for g in groups:
        b = pd.DataFrame(boots[g])
        r = {"group": g, "n_edited_docs": int((np.logical_or.reduce([groups[g][d] for d in dets_of(g)]) & h).sum())}
        for k, v in point[g].items():
            r[k], r[k + "_lo"], r[k + "_hi"] = v, b[k].quantile(0.025), b[k].quantile(0.975)
        rows.append(r)
    out = pd.DataFrame(rows).set_index("group")
    out.to_parquet(f"{W}/detector_edited{SUF}.parquet")
    pd.set_option("display.width", 250)
    print(out[["n_edited_docs", "shift_ai_diff", "shift_ai_diff_lo", "shift_ai_diff_hi", "shift_human_diff", "shift_human_diff_lo", "shift_human_diff_hi", "flag_ai_orig", "flag_ai_clean", "flag_ai_random"]].round(3).to_string())

    if not SUF:
        plot(out)


def plot(out):
    names = [g for g in ORDER if g in out.index]
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.5), sharey=True)
    for ax, nm, title in ((axs[0], "ai", "AI docs"), (axs[1], "human", "human docs")):
        for k, g in enumerate(names):
            v, lo, hi = out.loc[g, f"shift_{nm}_diff"], out.loc[g, f"shift_{nm}_diff_lo"], out.loc[g, f"shift_{nm}_diff_hi"]
            ax.errorbar(v, k, xerr=[[v - lo], [hi - v]], fmt="o", color=DEEP if g.startswith("fine-tuned") else GREY, ms=3.5, elinewidth=0.9)
        ax.axvline(0, color=GREY, lw=0.5)
        ax.margins(x=0.25)
        ax.set_xlabel(f"{title}, shift (SD)", fontsize=6)
    axs[0].set_yticks(range(len(names)), names, fontsize=5.5)
    axs[0].invert_yaxis()
    save(fig, "detectors_edited_by_training", "Standardized change of the detectors' AI score on the edited test documents when the artifact text is deleted, minus the change when the same number of random "
         "16-token windows is deleted, grouped by whether the detector was trained on the dataset. Scores are oriented so that higher means AI and divided by the detector's standard deviation on the original "
         "text; each dot is the mean over the detectors in the group of their mean change. Left, AI documents: negative means the artifact carried AI signal. Right, human documents: positive means it carried "
         "human signal. Bars: 95% percentile bootstrap intervals over documents (300 resamples).\n" + out.loc[names, ["n_edited_docs", "shift_ai_diff", "shift_ai_diff_lo", "shift_ai_diff_hi", "shift_human_diff", "shift_human_diff_lo", "shift_human_diff_hi"]].round(3).to_string())


if __name__ == "__main__":
    main()
