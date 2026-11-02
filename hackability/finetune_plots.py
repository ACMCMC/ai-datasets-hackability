import os

import numpy as np
import pandas as pd

from hackability.data import CFG
from hackability.plots import AQUA, DEEP, GREY, plt, save

W = CFG["work_dir"]
PROTOCOLS = [("", "concept spans, 1 pass"), ("fpown", "concept spans until none fire"), ("fpall", "all artifact concepts until none fire"), ("rxn", "regexes")]


def protocol_dots():
    """Margin change relative to the original text, for the artifact removal and for the control, on edited AI and human documents, per removal protocol."""
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    tab, y, ticks, labs = [], 0.0, [], []
    for g, gname in (("ai", "AI documents"), ("human", "human documents")):
        for tag, nm in PROTOCOLS:
            f = f"{W}/ft_edited{'_' + tag if tag else ''}.parquet"
            if not os.path.exists(f):
                continue
            a = pd.read_parquet(f).loc["all strata"]
            for key, c, off in (("clean", DEEP, 0.14), ("random", GREY, -0.14)):
                v, lo, hi = a[f"shift_{g}_{key}"], a[f"shift_{g}_{key}_lo"], a[f"shift_{g}_{key}_hi"]
                ax.errorbar(v, y + off, xerr=[[v - lo], [hi - v]], fmt="o", color=c, ms=3.5, elinewidth=0.9, label=None)
                tab.append((gname, nm, key, int(a[f"n_{g}"]), v, lo, hi))
            ticks.append(y)
            labs.append(f"{gname.split()[0]}: {nm}")
            y += 1
        y += 0.6
    ax.axvline(0, color=GREY, lw=0.5)
    ax.set_yticks(ticks, labs, fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlabel("logit margin change vs original (positive: toward AI)")
    ax.errorbar([], [], fmt="o", color=DEEP, label="artifact removed")
    ax.errorbar([], [], fmt="o", color=GREY, label="matched random windows removed")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    save(fig, "finetune_protocols_margin_shift", "Change of a fine-tuned RoBERTa-base's logit margin (AI minus human logit, mean of 3 seeds) on the edited test documents, relative to the original text, when the artifact "
         "evidence is deleted (dark) and when the same number of random 16-token windows is deleted (grey), for each removal protocol, on AI and on human documents. Dots: mean over edited documents; "
         "bars: 95% percentile bootstrap intervals over documents (300 resamples). Documents without a matched control are excluded from both arms.\n"
         + pd.DataFrame(tab, columns=["documents", "protocol", "deletion", "n", "mean change", "lo", "hi"]).round(3).to_string())


def text_left():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    tab = []
    for (tag, nm), c in zip(PROTOCOLS[:3], (GREY, DEEP, AQUA)):
        f = f"{W}/eval_sets{'_' + tag if tag else ''}.parquet"
        if not os.path.exists(f):
            continue
        e = pd.read_parquet(f, columns=["hit", "text", "text_clean"])
        h = e[e.hit]
        left = (h.text_clean.str.replace(r"\s", "", regex=True).str.len() / h.text.str.replace(r"\s", "", regex=True).str.len()).clip(0, 1).sort_values().to_numpy()
        ax.step(left, np.arange(1, len(left) + 1) / len(left), color=c, lw=1.2, label=nm)
        tab.append((nm, len(h), np.median(left), (left >= 0.5).mean(), (left >= 0.25).mean()))
    ax.set_xlabel("share of the text left after removal")
    ax.set_ylabel("share of edited documents")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    save(fig, "finetune_text_left", "Cumulative distribution, over the edited test documents, of the share of non-space characters that remains after the artifact evidence is deleted. A curve further to the "
         "right means less text was removed. Descriptive over all edited test documents, so no confidence interval.\n" + pd.DataFrame(tab, columns=["protocol", "edited docs", "median left", "share with >=50% left", "share with >=25% left"]).round(3).to_string())


def main():
    protocol_dots()
    text_left()


if __name__ == "__main__":
    main()
