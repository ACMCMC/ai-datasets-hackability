import numpy as np
import pandas as pd

from hackability.data import CFG, SUF
from hackability.plots import BLUE, DEEP, GREY, plt, save

W = CFG["work_dir"]
TRAINED = {"chatgpt-roberta": ["hc3"], "mage-longformer": ["mage"], "detective": ["mage"], "desklib": ["raid"], "fakespot-roberta": ["raid", "hc3", "ghostbuster", "turingbench", "mgtbench", "cheat"]}  # Fakespot: ApolloDFT data/README.md (RAID + 13 open datasets, not M4, MAGE, DetectRL, COLING M4GT, GPT-2 output or PAN24)
HELD_OUT_SPLIT = {"openai-roberta-base": ["gpt2output"], "openai-roberta-large": ["gpt2output"]}


def status(det, stratum):
    ds = stratum.split("/")[0]
    if det.startswith("ft-s"):
        return "fine-tuned on our train split"
    if ds in TRAINED.get(det, []):
        return "trained on the dataset"
    if ds in HELD_OUT_SPLIT.get(det, []):
        return "same dataset, held-out split"
    return "not trained on it"


ORDER = ["fine-tuned on our train split", "trained on the dataset", "same dataset, held-out split", "not trained on it"]


def plot(r):
    rng = np.random.default_rng(CFG["seed"])
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rows = []
    for k, name in enumerate(ORDER[::-1]):
        v = r.d_clean_vs_random[r.status == name].dropna().to_numpy()
        if not len(v):
            continue
        ax.scatter(v, k + rng.uniform(-0.28, 0.28, len(v)), s=4, color=BLUE, linewidths=0)
        m = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(1000)]
        lo, hi = np.percentile(m, [2.5, 97.5])
        ax.errorbar(v.mean(), k, xerr=[[v.mean() - lo], [hi - v.mean()]], fmt="o", color=DEEP, ms=4, elinewidth=1.2, capsize=2)
        rows.append((name, len(v), v.mean(), lo, hi))
    ax.axvline(0, color=GREY, lw=0.5)
    ax.set_yticks(range(len(rows)), [x[0] for x in rows][::-1], fontsize=6)
    ax.set_xlabel("AUROC change, artifact removal minus random removal")
    save(fig, f"detectors_by_training{SUF}", "AUROC change after removing the artifact text, relative to removing the same amount of random text, for every detector and stratum pair, grouped by whether the detector was trained on the stratum's dataset (sources in DETECTOR_TRAINING_DATA.md). Light dots: pairs; dark dot and bar: mean over pairs with a 95% percentile bootstrap interval over pairs (1,000 resamples). Negative means the artifact removal hurt more than random removal. Detectors and strata are not independent, so the interval describes the pairs shown, not new detectors.\n" + pd.DataFrame(rows, columns=["status", "pairs", "mean", "lo", "hi"]).round(4).to_string())


def main():
    r = pd.read_parquet(f"{W}/detector_results{SUF}.parquet")
    r["status"] = [status(d, s) for d, s in zip(r.detector, r.stratum)]
    r["sig_drop"] = r.d_clean_vs_random_hi < 0
    r["sig_rise"] = r.d_clean_vs_random_lo > 0
    g = r.groupby("status").agg(pairs=("n", "size"), median=("d_clean_vs_random", "median"), mean=("d_clean_vs_random", "mean"), worst=("d_clean_vs_random", "min"),
                                drops=("sig_drop", "sum"), rises=("sig_rise", "sum"))
    r.to_parquet(f"{W}/detector_by_training{SUF}.parquet")
    if not SUF:
        plot(r)
    pd.set_option("display.width", 220)
    print(g.round(3).to_string())
    print(r[r.status == "trained on the dataset"].groupby(["detector", r.stratum.str.split("/").str[0]]).agg(pairs=("n", "size"), median=("d_clean_vs_random", "median"),
          worst=("d_clean_vs_random", "min"), drops=("sig_drop", "sum")).round(3).to_string())
    print(r[r.sig_drop].sort_values("d_clean_vs_random")[["detector", "stratum", "status", "auc_orig", "d_clean_vs_random", "d_clean_vs_random_lo", "d_clean_vs_random_hi"]].head(15).round(3).to_string())


if __name__ == "__main__":
    main()
