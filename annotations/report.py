"""Contamination figure and list of the canonical artifacts, from stage 2 and stage 3 (files only, CPU; the TEST split is read for the class and dataset of each document, the cap is decided on val).
 figures/contamination_by_dataset.pdf and .txt: share of test documents contaminated by dataset and class (a document is contaminated when it matches the regular expression of a canonical artifact whose expression matches at most `cap` of all val documents), 95% Wilson intervals; figures/contamination_text_by_dataset.pdf and .txt: the same with the share of characters that the expressions match, 95% bootstrap intervals over documents
 figures/canonical_artifacts.tex: longtable (needs longtable and booktabs) with the name, description and number of variants of every canonical artifact, largest group first
Run: python -m annotations.report [--cap 0.05]"""
import glob
import json
import os
from collections import Counter
from dataclasses import dataclass, field

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import scipy.sparse as sp
from transformers import HfArgumentParser

from annotations.extract import CORPUS, FOLDER, load_split
from annotations.settings import HERE
from annotations.stats import wilson


OUT    = f"{os.path.dirname(HERE)}/figures"
INK    = "#1A1D21"
CLASS  = {0: ("Human", "#002D72"), 1: ("AI", "#D50000")}   # Blue Deep / Red Optimistic (design.overrides.md)
KEEP   = "\u201c\u201d\u2013\u2026"
ESCAPE = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}", "<": "\\textless{}", ">": "\\textgreater{}", "`": "'"}

CAPTION = "Canonical artifacts, one per group of near-duplicate artifacts, with the description written by Qwen4 and the number of artifacts in the group."


@dataclass
class Arguments:
    cap: float = field(default=0.05, metadata={"help": "Artifacts whose expression matches more than this share of the val documents are ignored in the contamination (one of the caps of stage3 --step spans)"})
    units: str = field(default="documents,text", metadata={"help": "Contamination figures: documents (share of documents) and text (share of characters, needs stage3 --step spans)"})


def tex(text):
    # characters outside ASCII and the typographic quotes, dashes and ellipsis are written as their code point (the descriptions quote corrupted text, which most LaTeX fonts cannot typeset)
    return "".join(ESCAPE.get(ch, ch if ord(ch) < 128 or ch in KEEP else f"\\texttt{{U+{ord(ch):04X}}}") for ch in text)


def interval(hit, size, unit, rng):
    # share of documents (95% Wilson interval) or of characters (95% bootstrap interval over documents, which are what is independent); `hit` and `size` are per document
    if unit == "documents":
        k, n = hit.sum(), len(hit)
        return k / n, *wilson(k, n)
    draws = rng.integers(0, len(hit), size=(2000, len(hit)))
    boot = hit[draws].sum(1) / size[draws].sum(1)
    return hit.sum() / size.sum(), *np.percentile(boot, [2.5, 97.5])


def contamination(cap, unit):
    z = np.load(f"{FOLDER}/stage3_matches.npz")
    clusters = json.load(open(f"{FOLDER}/stage3_clusters.json"))
    canon = sorted(clusters["levels"]["variant"]["canonical"].values())
    M = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))[canon].tocsr()
    prevalence = np.diff(M.indptr) / M.shape[1]   # decided on val
    keep = np.flatnonzero((prevalence > 0) & (prevalence <= cap))
    load_split(split="test")
    c, test = CORPUS["test"], np.load(f"{FOLDER}/stage3_test.npz")
    M = sp.csr_matrix((test["match_data"], test["match_indices"], test["match_indptr"]), shape=tuple(test["shape"]))
    size = np.array([len(t) for t in c["text"]])
    if unit == "documents":
        hit = (np.asarray(M[keep].sum(0)).ravel() > 0).astype(float)
    else:
        hit = test["union"][list(test["caps"]).index(cap)].astype(float)
    dataset, label = np.array([c["names"][k].split("/")[0] for k in c["code"]]), np.array(c["label"])
    names = sorted(set(dataset), key=lambda d: -hit[dataset == d].sum() / (len(hit[dataset == d]) if unit == "documents" else size[dataset == d].sum()))
    for f in glob.glob(os.path.expanduser("~/.local/share/fonts/IBMPlexSans-*.ttf")):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "IBM Plex Sans", "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(3.6, 0.2 * len(names) + 0.5))
    rng = np.random.default_rng(0)
    for offset, (cls, (name, color)) in zip((-0.2, 0.2), CLASS.items()):
        rows = [(i, interval(hit[m], size[m], unit, rng)) for i, d in enumerate(names) if (m := (dataset == d) & (label == cls)).any()]
        p, lo, hi = np.array([r for _, r in rows]).T
        ax.errorbar(100 * p, np.array([i for i, _ in rows]) + offset, xerr=[100 * (p - lo), 100 * (hi - p)], fmt="o", ms=2.5, color=color, elinewidth=0.6, capsize=0, label=name)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(f"Contaminated {'documents' if unit == 'documents' else 'text'} (%)")
    ax.legend(frameon=False, fontsize=6, handletextpad=0.3, borderaxespad=0.2, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.2)
    stem = "contamination_by_dataset" if unit == "documents" else "contamination_text_by_dataset"
    fig.savefig(f"{OUT}/{stem}.pdf")
    what = ("Share of test documents contaminated, by dataset and class (human or AI). A document is contaminated when it matches the regular expression of at least one canonical artifact" if unit == "documents" else
            "Share of the characters of the test documents that canonical artifacts match, by dataset and class (human or AI). Every match of the regular expression of an artifact counts, with overlapping matches counted once")
    interval_text = "95% Wilson intervals over documents" if unit == "documents" else "95% bootstrap intervals (2,000 resamples of the documents, the ratio of matched to total characters in each resample)"
    open(f"{OUT}/{stem}.txt", "w").write(
        f"{what} (the canonical artifact of a group of near-duplicates) whose expression matches at most {100 * cap:g}% of all validation documents (the cap is decided on the validation split, the contamination is measured on the test split); {len(keep)} of the {len(canon)} canonical artifacts qualify. "
        f"The expressions are the ones Qwen4 wrote in stage 2. Datasets are sorted by overall contamination. Bars show {interval_text}. A dataset with no documents of a class has no point for it.\n")


def canonical_table():
    clusters = json.load(open(f"{FOLDER}/stage3_clusters.json"))
    ids, level = clusters["ids"], clusters["levels"]["variant"]
    rows = {r["id"]: r["best"]["proposal"] for r in map(json.loads, open(f"{FOLDER}/stage2.jsonl")) if r["verdict"] == "artifact"}
    size = Counter(level["labels"])
    canon = sorted(sorted(level["canonical"].values()), key=lambda k: -size[level["labels"][k]])
    lines = ["\\begin{longtable}{@{}p{0.28\\linewidth}p{0.62\\linewidth}r@{}}", f"\\caption{{{CAPTION}}}\\label{{tab:canonical-artifacts}} \\\\", "\\toprule", "Canonical artifact & Description & Artifacts \\\\", "\\midrule", "\\endhead"]
    lines += [f"{tex(rows[ids[k]]['artifact'])} & {tex(rows[ids[k]]['description'])} & {size[level['labels'][k]]} \\\\" for k in canon]
    open(f"{OUT}/canonical_artifacts.tex", "w").write("\n".join(lines + ["\\bottomrule", "\\end{longtable}"]) + "\n")


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    for unit in args.units.split(","):
        contamination(cap=args.cap, unit="documents" if unit == "documents" else "text")
    canonical_table()


if __name__ == "__main__":
    main()
