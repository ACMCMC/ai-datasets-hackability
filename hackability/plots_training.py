import os

import pandas as pd

from hackability.data import CFG
from hackability.plots import AQUA, DEEP, GREY, plt, save

W = CFG["work_dir"]


def ablation():
    v = pd.read_parquet(f"{W}/ablation_values.parquet")
    v = v[v.scope == "edited"]
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True)
    names = {"orig": "trained on original text", "clean": "trained with artifacts removed", "random": "trained with random windows removed"}
    cols = {"orig": GREY, "clean": DEEP, "random": AQUA}
    lab = {"orig": "scored on original", "clean": "artifact removed", "random": "random removed"}
    for ax, m, xl in ((axs[0], "tpr", "TPR at 1% FPR"), (axs[1], "auc", "AUROC")):
        for k, t in enumerate(["orig", "clean", "random"]):
            for j, s in enumerate(["orig", "clean", "random"]):
                x = v[(v.trained_on == t) & (v.scored_on == s) & (v.metric == m)].iloc[0]
                ax.errorbar(x.value, k + (j - 1) * 0.22, xerr=[[x.value - x.lo], [x.hi - x.value]], fmt="o", color=cols[s], ms=3, elinewidth=0.8, label=lab[s] if k == 0 else None)
        ax.set_xlabel(xl, fontsize=6)
    axs[0].set_yticks(range(3), [names[t] for t in ["orig", "clean", "random"]], fontsize=5.5)
    axs[0].invert_yaxis()
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=5.5, loc="lower center", ncol=3)
    fig.subplots_adjust(bottom=0.27)
    save(fig, "ablation_train_on_cleaned", "Train-time ablation, on the edited test documents (those in which artifact evidence was found). RoBERTa-base trained on the same train documents with the text as it is, with the artifact "
         "evidence deleted, or with the same number of random 16-token windows deleted, and scored on the test documents as they are (grey), with the artifact evidence deleted (dark) and with random windows deleted "
         "(light). TPR at 1% FPR uses one threshold per model, set on the original human test documents of all strata. Dots: mean over seeds; bars: 95% percentile bootstrap intervals over documents (300 resamples).\n"
         + v[["trained_on", "scored_on", "metric", "value", "lo", "hi", "n_models"]].round(4).to_string())


def main():
    if os.path.exists(f"{W}/ablation_values.parquet"):  # written by hackability.ablation once the training variants are scored
        ablation()


if __name__ == "__main__":
    main()
