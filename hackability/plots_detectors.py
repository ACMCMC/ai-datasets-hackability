import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hackability.data import CFG
from hackability.plots import AQUA, DEEP, GREY, PURPLE, save

W = CFG["work_dir"]
NAMES = {"binoculars": "Binoculars", "chatgpt-roberta": "ChatGPT-RoBERTa", "desklib": "desklib", "detective": "DeTeCtive", "fakespot-roberta": "Fakespot",
         "fast-detectgpt": "Fast-DetectGPT", "mage-longformer": "MAGE-Longformer", "openai-roberta-base": "OpenAI RoBERTa-base",
         "openai-roberta-large": "OpenAI RoBERTa-large", "radar": "RADAR"}
CI = ("95% percentile bootstrap, {n} resamples of the evaluation documents of the stratum, paired across conditions (every condition is "
      "recomputed on the same resampled documents)")


def delta_plot(d, col, xlabel, name, text, annotated=False):
    d = d.assign(label=d.detector.map(NAMES)).sort_values(["label", col])
    order = d.groupby("label")[col].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    ax.axvline(0, color=GREY, lw=0.6)
    notes = []
    for y, lab in enumerate(order):
        g = d[d.label == lab]
        jitter = np.linspace(-0.25, 0.25, len(g)) if len(g) > 1 else [0]
        for (_, r), j in zip(g.iterrows(), jitter):
            c = DEEP if r.reported else AQUA
            ax.plot([r[col + "_lo"], r[col + "_hi"]], [y + j] * 2, color=c, lw=0.5)
            ax.plot(r[col], y + j, "o", ms=2.5, color=c, mew=0)
        if annotated:
            r = g.loc[g[col].abs().idxmax()]
            if abs(r[col]) >= 0.04:
                notes.append(f"{lab} / {r.stratum}: {r[col]:+.3f}")
                ax.annotate(r.stratum, (r[col], y + jitter[list(g.index).index(r.name)]), xytext=(8 if r[col] < 0 else -8, 8), textcoords="offset points", fontsize=5.5, color=PURPLE,
                            ha="left" if r[col] < 0 else "right", arrowprops={"arrowstyle": "-", "color": PURPLE, "lw": 0.4}, bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.3})
    ax.set_yticks(range(len(order)), order, fontsize=6.5)
    ax.set_xlabel(xlabel)
    save(fig, name, text + " Dark blue: strata of datasets the detector reports on; light blue: other contaminated strata. " + CI.format(n=CFG["detector_analysis"]["n_boot"]) + ".",
         annotated, "largest effect per detector (>= 0.04 AUROC): " + "; ".join(notes) if annotated else None)


def original_vs_cleaned(d, cleaned, name, text):
    d = d[d.reported]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0.4, 1], [0.4, 1], color=GREY, lw=0.6)
    cm = plt.get_cmap("plasma")
    dets = sorted(d.detector.unique())
    for k, det in enumerate(dets):
        g = d[d.detector == det]
        ax.errorbar(g.auc_orig, g[f"auc_{cleaned}"], xerr=[g.auc_orig - g.auc_orig_lo, g.auc_orig_hi - g.auc_orig],
                    yerr=[g[f"auc_{cleaned}"] - g[f"auc_{cleaned}_lo"], g[f"auc_{cleaned}_hi"] - g[f"auc_{cleaned}"]], fmt="o", ms=3, elinewidth=0.4,
                    color=cm(k / max(1, len(dets) - 1)), label=NAMES[det], mew=0)
    ax.set_xlabel("AUROC, original")
    ax.set_ylabel("AUROC, cleaned")
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    save(fig, name, text + " Only (detector, stratum) pairs of datasets the detector reports on. " + CI.format(n=CFG["detector_analysis"]["n_boot"]) + ".")


def main(tag=""):
    suf = f"_{tag}" if tag else ""
    d = pd.read_parquet(f"{W}/detector_results{suf}.parquet")
    kind = {"": "concept-span removal", "mt": "concept-span removal on the held-out MAGE test split", "rxn": "regex removal"}[tag]
    delta_plot(d, "d_clean_vs_random", "AUROC change vs random-span control", f"detectors_clean_vs_random{suf}",
               f"Effect of artifact removal on detector AUROC, per (detector, stratum), using {kind}: AUROC on cleaned documents minus AUROC when the same number of characters/cells "
               "is deleted at random positions of the same documents (negative = lower AUROC).")
    delta_plot(d, "d_filtered_vs_random", "AUROC change vs random-filter control", f"detectors_filtered_vs_random{suf}",
               "Effect of dropping the artifact-bearing documents (no text edited) on detector AUROC, minus the effect of dropping the same number of random documents of the "
               "same class, averaged over 10 random draws (negative = artifact documents were easier than average).")
    delta_plot(d, "d_clean_vs_random", "AUROC change vs random-span control", f"detectors_clean_vs_random{suf}",
               f"Effect of artifact removal on detector AUROC using {kind}, as above.", annotated=True)
    sh = pd.read_parquet(f"{W}/detector_shift{suf}.parquet").rename(columns={"lo": "reliance_lo", "hi": "reliance_hi"})
    sh = sh.merge(d[["detector", "stratum", "reported"]], on=["detector", "stratum"])
    delta_plot(sh, "reliance", "score shift on artifact documents (SD)", f"detectors_reliance_shift{suf}",
               f"How much removing the artifact moves a detector's score on the artifact-bearing documents, relative to deleting the same amount of random text ({kind}). "
               "Each point is one (detector, stratum, class) group; positive = removal pushed the documents away from their true class, i.e. the detector leaned on the artifact. "
               "Units: standard deviations of the stratum's original scores.")
    original_vs_cleaned(d, "clean", f"auroc_original_vs_cleaned{suf}", f"Detector AUROC on original versus artifact-cleaned documents ({kind}); points below the diagonal lost performance.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
