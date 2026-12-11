"""Figures of every annotated feature, coloured by the Qwen label of round 4 on all features, with the absolute stratum skew on the vertical axis (|P(AI | feature, stratum) - P(AI | stratum)| in the dominant stratum), so that features skewed towards AI and towards human fall in the same region:
 skew_vs_concentration: horizontal axis = the number of strata that hold half of the feature's activations (how concentrated it is in a few datasets, round 4 filter 2)
 skew_stratum_vs_global: horizontal axis = the absolute skew over the whole corpus, |P(AI | feature) - P(AI)|
Each has a .pdf, a .txt and an .annotated.pdf (design.md section 5). Reads only files: ds_filters.json (made by hackability.ds_filters), round4/all/key.json and ann_qwen.json. Deterministic (the horizontal jitter of the first figure is seeded).
Run: python -m annotations.plot_skew"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.stats import spearmanr

from annotations.files import read_json
from annotations.settings import EXPORT, HERE
from annotations.stats import wilson


OUT      = f"{os.path.dirname(HERE)}/figures"
STAGE1   = "#00B8CC"   # Aqua Bright
ARTIFACT = "#007ACC"   # Blue Medium
STAGE3   = "#002D72"   # Blue Deep
OTHER    = "#9AA5B1"   # cool grey
RULE     = "#D5DAE0"
INK      = "#1A1D21"
PURPLE   = "#C200D6"   # annotations only (design.overrides.md)
SHOWN    = {  # feature: (label, group); chosen by reading the snippets and Qwen's reasons
    (7, 13871): ("HTML line breaks", "artifact"), (7, 3129): ("leading blank line", "artifact"), (7, 660): ("leaked prompt text", "artifact"),
    (13, 1994): ("'this paper'", "passed both filters, not shortlisted"), (17, 7221): ("LaTeX symbols", "passed both filters, not shortlisted"), (17, 8598): ("letter y pieces", "passed both filters, not shortlisted"),
    (17, 8881): ("the word potential", "skewed, spread over many strata"), (17, 15770): ("the word of", "skewed, spread over many strata"),
    (22, 10168): ("the word label", "no stratum skew"), (7, 11087): ("is, are, will", "no stratum skew"), (7, 2806): ("generic nouns", "no stratum skew"),
}


def load():
    filters = read_json(path=f"{EXPORT}/ds_filters.json")
    key     = read_json(path=f"{HERE}/round4/all/key.json")
    labels  = read_json(path=f"{HERE}/round4/all/ann_qwen.json")["labels"]
    ids     = list(labels)
    verdict = {r["id"]: r["verdict"] for r in map(json.loads, open(f"{HERE}/round4/all/stage2.jsonl"))}
    groups  = read_json(path=f"{HERE}/round4/all/stage3_clusters.json")
    canon   = {groups["ids"][k] for k in groups["levels"]["variant"]["canonical"].values()}
    pick    = lambda name: np.array([filters[name][key[i]["row"]] for i in ids])
    return {"global": pick("skew_global_val"), "k_half": pick("k_half"), "y": pick("skew_val"), "artifact": np.array([labels[i]["label"] == "artifact" for i in ids]), "kept": np.array([verdict.get(i) == "artifact" for i in ids]), "rejected": np.array([verdict.get(i) == "not_artifact" for i in ids]), "canonical": np.array([i in canon for i in ids]),
            "ids": [(key[i]["layer"], key[i]["feature"]) for i in ids], "reasons": [labels[i]["reason"] for i in ids], "keys": ids, "layers": np.array([key[i]["layer"] for i in ids]), "threshold": filters["filters"]["min_skew"], "median_k": filters["median_k_half"]}


def style():
    for f in glob.glob(os.path.expanduser("~/.local/share/fonts/IBMPlexSans-*.ttf")):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "IBM Plex Sans", "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def draw(d, spec, annotate, path):
    x = d[spec["x"]].astype(float)
    if spec.get("abs"):
        x = np.abs(x)
    if spec["log"]:
        x = x * np.exp(np.random.default_rng(0).uniform(-0.1, 0.1, len(x)))  # seeded jitter, the counts are integers
    y, kept, rejected, canonical = np.abs(d["y"]), d["kept"], d["rejected"], d["canonical"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6) if annotate else (3.4, 3.2))
    ax.axhline(d["threshold"], color=RULE, linewidth=0.5, zorder=0)
    if spec["vline"]:
        ax.axvline(spec["vline"](d), color=RULE, linewidth=0.5, zorder=0)
    # the furthest stage a feature reached, in blue from light (stage 1) to dark (stage 3)
    for mask, color, label in ((d["artifact"] == 0, OTHER, "Not shortlisted"), (rejected, STAGE1, "Shortlisted"), (kept & ~canonical, ARTIFACT, "Artifact"), (canonical, STAGE3, "Canonical artifact")):
        ax.scatter(x[mask], y[mask], s=2.5, marker="s", linewidths=0, color=color, label=label, zorder=1 + (color != OTHER))
    if spec["log"]:
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
    if annotate:
        for layer_feature, (text, _) in SHOWN.items():
            i = d["ids"].index(layer_feature)
            ax.scatter(x[i], y[i], s=14, marker="s", facecolors="none", edgecolors=PURPLE, linewidths=0.8, zorder=3)
            ax.annotate(text, xy=(x[i], y[i]), xytext=spec["offsets"][layer_feature], textcoords="offset points", fontsize=6, color=INK, ha="center",
                        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": PURPLE, "linewidth": 0.5, "boxstyle": "square,pad=0.25"},
                        arrowprops={"arrowstyle": "-", "color": PURPLE, "linewidth": 0.6, "shrinkA": 0, "shrinkB": 3})
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel("Absolute stratum skew")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc=spec["legend"], fontsize=6, handletextpad=0.3, borderaxespad=0.2, markerscale=2.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def regions_concentration(d):
    # the two filters of round 4 (skewed inside the stratum, concentrated in few strata); likely = both
    skewed, concentrated = np.abs(d["y"]) >= d["threshold"], d["k_half"] <= d["median_k"]
    return [("all annotated features", np.ones_like(skewed)), ("both filters (likely)", skewed & concentrated), ("skewed only", skewed & ~concentrated), ("concentrated only", ~skewed & concentrated), ("neither", ~skewed & ~concentrated)]


def regions_global(d):
    # how the stratum skew relates to the global skew; no constant besides the filter threshold
    big, same = np.abs(d["y"]) >= d["threshold"], np.sign(d["global"]) == np.sign(d["y"])
    return [("all annotated features", np.ones_like(big)), ("small stratum skew", ~big), ("large stratum skew, same sign as the global skew", big & same), ("large stratum skew, opposite sign", big & ~same)]


FIGURES = {
    "skew_vs_concentration": {
        "x": "k_half", "log": True, "xlabel": "Strata for half of the activations", "vline": lambda d: d["median_k"], "legend": "upper right", "regions": regions_concentration,
        "offsets": {(7, 13871): (50, -10), (7, 3129): (-10, 62), (7, 660): (-14, -58), (13, 1994): (-34, 54), (17, 7221): (38, 58), (17, 8598): (60, 34), (17, 8881): (46, 38), (17, 15770): (50, 40), (22, 10168): (-74, 22), (7, 11087): (-36, 36), (7, 2806): (12, 40)},
        "caption": "Horizontal axis (log scale, with a small seeded horizontal jitter because the counts are integers): the number of strata, of 70, that hold half of the feature's activations, where each stratum counts by its firing rate (round 4 filter 2). The vertical line is the median of that count over the eligible skewed features; features to its left are concentrated in few strata.",
        "reading": "The upper left corner holds features that are skewed inside a stratum, towards AI or towards human, and concentrated in few strata, the combination that marks a likely artifact (shortlisted features are the ones the stage 1 judge kept).",
    },
    "skew_stratum_vs_global": {
        "x": "global", "abs": True, "log": False, "xlabel": "Absolute global skew", "vline": None, "legend": "upper left", "regions": regions_global,
        "offsets": {(7, 13871): (-54, -8), (7, 3129): (64, 28), (7, 660): (68, 6), (13, 1994): (-40, 34), (17, 7221): (-56, 24), (17, 8598): (-8, 34), (17, 8881): (-92, 12), (17, 15770): (-92, -10), (22, 10168): (40, 22), (7, 11087): (40, 34), (7, 2806): (4, 30)},
        "caption": "Horizontal axis: absolute global skew, |P(AI | feature) - P(AI)| over all validation documents.",
        "reading": "A feature above the diagonal is more skewed inside its stratum than over the corpus as a whole.",
    },
}


def write_text(d, name, spec):
    rows = "\n".join(f"- {label}: {int(m.sum())} features, {int(d['artifact'][m].sum())} shortlisted, {int(d['kept'][m].sum())} artifacts ({100 * d['kept'][m].mean():.1f}% of the features, 95% Wilson CI {100 * wilson(int(d['kept'][m].sum()), int(m.sum()))[0]:.1f}% to {100 * wilson(int(d['kept'][m].sum()), int(m.sum()))[1]:.1f}%), {int(d['canonical'][m].sum())} canonical artifacts" for label, m in spec["regions"](d))
    rho = spearmanr(d[spec["x"]], d["y"])[0]
    groups = {g: ", ".join(f"L{a}.{b} ({t})" for (a, b), (t, h) in SHOWN.items() if h == g) for g in dict.fromkeys(h for _, h in SHOWN.values())}
    shown  = "; ".join(f"{g}: {names}" for g, names in groups.items())
    with open(f"{OUT}/{name}.txt", "w") as f:
        f.write(f"""Title: Absolute stratum skew against {spec['xlabel'].lower()}

Caption: Each square is one DetectorScope feature that fires in at least 0.1% of the validation documents and in at least 10 documents of each class ({len(d['y'])} features with 10 snippets per class). Vertical axis: absolute stratum skew, |P(AI | feature, stratum) - P(AI | stratum)| in the stratum where the feature fires most (a stratum is a dataset and domain pair), so the direction (AI or human) is not shown. {spec['caption']} Color is the furthest stage a feature reached. Grey (not shortlisted): not shortlisted by Qwen3.8-27B in stage 1 ({int((d['artifact'] == 0).sum())}). Light blue (shortlisted): shortlisted in stage 1 and rejected by Qwen4-35B-A3B in stage 2 ({int(d['rejected'].sum())}). Medium blue (artifact): an artifact after stage 2 that stage 3 merged into the group of another artifact ({int((d['kept'] & ~d['canonical']).sum())}). Dark blue (canonical artifact): the canonical artifact of its group in stage 3 ({int(d['canonical'].sum())}). The horizontal line marks the filter threshold of {d['threshold']}. {spec['reading']}

Shortlisted features, artifacts and canonical artifacts by region:
{rows}
Spearman correlation between the two signed quantities (stratum skew and the horizontal quantity): {rho:.2f}.

Details: all values are on the validation split (114,258 documents) from hackability.ds_filters (ds_filters.json). Labels: annotations/round4/all/ann_qwen.json (stage 1, one run per feature with the round 4 prompt) and annotations/round4/all/stage2.jsonl (stage 2 verdicts). Wilson intervals are for proportions of features; no interval is drawn on the points. The annotated version (.annotated.pdf, larger canvas) marks {len(SHOWN)} features chosen by reading their snippets and the reasons of the labeling model, to show the variety of tags. {shown}. Reproduce with: python -m annotations.plot_skew.
""")
    print(name, "\n" + rows, f"\nSpearman {rho:.2f}", flush=True)


def main():
    d = load()
    style()
    os.makedirs(OUT, exist_ok=True)
    for name, spec in FIGURES.items():
        draw(d=d, spec=spec, annotate=False, path=f"{OUT}/{name}.pdf")
        draw(d=d, spec=spec, annotate=True, path=f"{OUT}/{name}.annotated.pdf")
        write_text(d=d, name=name, spec=spec)
    for layer_feature in SHOWN:
        i = d["ids"].index(layer_feature)
        print(layer_feature, "k_half", d["k_half"][i], "stratum skew", d["y"][i], "global skew", d["global"][i], "artifact", d["kept"][i])


if __name__ == "__main__":
    main()
