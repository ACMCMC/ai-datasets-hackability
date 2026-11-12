"""results/RESULTS.md: every number of the report, read from the work directory (nothing is typed in by hand). Sections whose inputs do not exist yet say so."""
import json
import os

import numpy as np
import pandas as pd

from hackability.data import CFG

W, K = CFG["work_dir"], CFG["contamination"]
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
def md(df, fmt=3, index=True):
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    f = lambda v: f"{v:.{fmt}f}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else ("" if isinstance(v, float) else str(v))
    rows = [([i] if index else []) + list(r) for i, r in zip(df.index, df.values.tolist())]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in rows]) + "\n"


def have(*names):
    return all(os.path.exists(f"{W}/{n}") for n in names)


def ci(r, k, d=2):
    return f"{r[k]:+.{d}f} ({r[k + '_lo']:+.{d}f}, {r[k + '_hi']:+.{d}f})"


def corpus():
    d = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    sp = pd.read_parquet(f"{W}/splits.parquet").iloc[:, 0]
    n_strata = d.groupby(["dataset", "domain"]).ngroups
    t = d.groupby("dataset").agg(documents=("label", "size"), strata=("domain", "nunique"), ai_share=("label", "mean"))
    return (f"The corpus has {len(d):,} documents from {d.dataset.nunique()} datasets in {n_strata} dataset/domain strata (at most {CFG['cap_per_class_stratum']:,} per class and stratum). A stratum is the unit of analysis, because "
            f"artifacts are specific to a dataset and a domain. Documents are split 50/25/25 into train ({int((sp == 0).sum()):,}), val ({int((sp == 1).sum()):,}) and test ({int((sp == 2).sum()):,}), stratified by stratum and label. "
            "The detector, the SAEs and the substring discovery use train documents only; every curation step (scores, judge evidence, thresholds) uses val documents; every reported measurement uses test documents.\n\n" + md(t.astype({"documents": str, "strata": str}).assign(documents=lambda x: x.documents.astype(int).map("{:,}".format)) if False else t.assign(documents=t.documents.map("{:,}".format), strata=t.strata.astype(str))))


def features():
    """The DetectorScope runs on our corpus (hackability.ds_*): threshold sweep, judge tags, and what the head leans on. Tables only; every number is read from the export directory."""
    E = f"{W}/detectorscope/export"
    if not all(os.path.exists(f"{E}/{n}") for n in ("ds_sweep.json", "ds_features.json", "ds_artifact.json", "ds_tags.parquet")):
        return "# Part A: features of an interpretable detector (DetectorScope library)\n\nNot run yet.\n"
    S, F, A = (json.load(open(f"{E}/{n}.json")) for n in ("ds_sweep", "ds_features", "ds_artifact"))
    T = pd.read_parquet(f"{E}/ds_tags.parquet")
    rows = pd.DataFrame(S["rows"])
    out = ["# Part A: features of an interpretable detector (DetectorScope library)\n",
           "The library (https://github.com/google-deepmind/detectorscope) run on our corpus: Gemma-2-2b fine-tuned as the detector on a stratified quarter of the train split, one SAE per layer (7, 13, 17, 22) fine-tuned on its residual stream, "
           "the features with the largest absolute log odds ratio described and scored by the local Qwen judge, and a sparse logistic-regression head per threshold on the description score. "
           f"Documents below are the test sample of {S['n_test']:,} documents ({S['n_human']:,} human, {S['n_ai']:,} AI), stratified by dataset and domain. {len(F['layer']):,} features were described.\n",
           "## Threshold sweep (test sample)\n",
           md(rows.assign(tau=rows.tau.map("{:.2f}".format))[["tau", "n_usable", "n_weighted", "active", "auroc", "accuracy", "recall_at_5_fpr", "recall_at_1_fpr"]].rename(columns={
               "tau": "threshold", "n_usable": "features it may use", "n_weighted": "with a weight", "active": "active per document", "recall_at_5_fpr": "recall at 5% FPR", "recall_at_1_fpr": "recall at 1% FPR"}), 3, index=False),
           "## AUROC per dataset at the thresholds of the paper's main tables and released detectors (test sample)\n"]
    per = pd.DataFrame({f"{t:.2f}": rows[rows.tau == t].per_dataset.iloc[0] for t in (S["paper"]["main"], S["paper"]["default"])})
    per.insert(0, "test docs", pd.Series({d["name"]: d["n"] for d in S["datasets"]}).reindex(per.index).astype(int).map("{:,}".format))
    per.index.name = "dataset"
    out.append(md(per, 3))
    tag = T.tag.to_numpy()
    out += ["## Judge tags\n",
            "A feature is an artifact when it is induced only by the generation process of the dataset and is not representative of the underlying distribution of human against AI text. Qwen answers twice per feature with the strongest snippets "
            "inside the feature's dominant dataset and domain (human and AI) and in other datasets, and how often it fires in each class; a feature is tagged only when both answers agree.\n",
            md(pd.crosstab(pd.Series(F["layer"], name="layer"), pd.Series(tag, name="tag")), 0),
            "Against our numeric tests on the same features (at least 20 firing val documents in the dominant stratum, skew of at least 0.25, no carry-over to unrelated strata; test replication not required here):\n",
            md(pd.crosstab(pd.Series(np.where(np.array(A["passes"]) == 1, "pass", "fail"), name="numeric tests"), pd.Series(tag, name="judge tag")), 0)]
    w = np.abs(np.array(F["weights"]))
    lines = []
    for t in (S["paper"]["main"], S["paper"]["default"]):
        j = S["taus"].index(t)
        used = w[:, j] > 0
        lines.append({"threshold": f"{t:.2f}", "features with a weight": int(used.sum()), **{f"tagged {k}": int((used & (tag == k)).sum()) for k in ("artifact", "not artifact", "disagree")},
                      "share of absolute weight on artifact-tagged features": float(w[tag == "artifact", j].sum() / w[:, j].sum())})
    out += ["## What the head uses\n", md(pd.DataFrame(lines), 3, index=False)]
    j = S["taus"].index(S["paper"]["default"])
    top = np.argsort(-(w[:, j] * (tag == "artifact")))[:15]
    top = [i for i in top if w[i, j] > 0]
    sign = np.array(F["weights"])[:, j]
    out += [f"Artifact-tagged features with the largest head weight at threshold {S['paper']['default']:.2f} (weight is positive towards AI), with the judge's first answer:\n",
            md(pd.DataFrame({"layer": [F["layer"][i] for i in top], "feature": [F["feature"][i] for i in top], "description": [F["terse"][i] for i in top], "weight": [f"{sign[i]:+.3f}" for i in top],
                             "dominant stratum": [A["stratum"][i] for i in top], "judge reason": [T.reason_0.iloc[i].replace("|", "/") for i in top]}), 3, index=False)]
    return "\n".join(out)


def substrings():
    """Shared substrings (hackability.substr, substr_rank, substr_tag): what the suffix-array detector finds and how its val ranking holds on test. Tables only."""
    if not have("substr_candidates.parquet", "substr_groups.pkl", "substr_scored.parquet"):
        return "# Part B: shared substrings\n\nNot run yet.\n"
    c = pd.read_parquet(f"{W}/substr_scored.parquet")
    g = pd.read_pickle(f"{W}/substr_groups.pkl")
    cand = c.set_index("row")
    for a, b in (("skew_val", "skew_val"), ("skew_test", "skew_test"), ("n_val", "n_val"), ("n_test", "n_test"), ("out_skew", "out_skew"), ("n_out", "n_out")):
        g[a] = cand.loc[g.row, b].to_numpy()
    L = c.string.str.len()
    out = ["# Part B: shared substrings (no n-gram size)\n",
           "Every maximal repeated substring of a stratum (it cannot be extended left or right without losing occurrences) found in at least 15 train documents of the stratum, whatever its length, found with a suffix array over the stratum's train, val and test documents. "
           "A candidate is measured when its train skew is at least 0.20 and, on val, it occurs in at least 20 documents with a skew of at least 0.25 inside the stratum. "
           "Each gets one score from val only, the lower 95% bound of the absolute skew inside minus the skew in unrelated strata in the same direction; the best 150 of a stratum are grouped by the documents they occur in.\n",
           md(pd.DataFrame({"measured on val": [f"{len(c):,}"], "strata with some": [str(c.stratum.nunique())], "median length (characters)": [str(int(L.median()))], "share of at least 20 characters": [f"{(L >= 20).mean():.3f}"],
                            "groups": [f"{len(g):,}"]}), 3, index=False),
           "## How the val ranking holds on test\n",
           md(pd.DataFrame({"groups": [f"{len(g):,}"], "test skew has the sign of the val skew": [float((np.sign(g.skew_val) == np.sign(g.skew_test)).mean())], "absolute test skew at least 0.25": [float((g.skew_test.abs() >= 0.25).mean())],
                            "correlation of val and test skew": [float(np.corrcoef(g.skew_val, g.skew_test)[0, 1])]}), 3, index=False),
           "## Groups by dataset\n"]
    gd = g.assign(dataset=g.stratum.str.split("/").str[0]).groupby("dataset").agg(groups=("string", "size"), strata=("stratum", "nunique"), best_score=("score", "max"))
    gd = gd.sort_values("groups", ascending=False).astype({"groups": str, "strata": str})
    out.append(md(gd, 3))
    top = g.head(25)
    out += ["## The 25 best groups by score\n", md(pd.DataFrame({"stratum": top.stratum, "string": [json.dumps(x, ensure_ascii=False).replace("|", "/")[:70] for x in top.string], "score": top.score, "val docs": top.n_val.astype(str),
                                                                 "skew val": top.skew_val, "skew test": top.skew_test, "skew elsewhere": top.out_skew, "docs elsewhere": top.n_out.astype(str), "variants": top.n_variants.astype(str)}), 3, index=False)]
    if have("substr_tags.json"):
        t = pd.Series(json.load(open(f"{W}/substr_tags.json"))["tag"])
        out += ["## Judge tags\n", "The local judge, under the definition of an artifact as a feature induced only by the generation process of the dataset, answers twice per group and a group is tagged only when both answers agree.\n",
                md(pd.DataFrame({"count": t.value_counts()}).rename_axis("tag"), 0)]
    return "\n".join(out)


def deduplication():
    """The sweep behind the threshold of hackability.dedup. Table only."""
    from hackability.dedup import CORR, MIN_SHARED
    if not have("dedup_sweep.parquet"):
        return "# Part C: one finding found by both sources\n\nNot run yet.\n"
    sw = pd.read_parquet(f"{W}/dedup_sweep.parquet")
    sw = sw.assign(threshold=sw.threshold.map("{:.1f}".format), **{c: sw[c].astype(str) for c in sw.columns[2:]})
    return "\n".join(["# Part C: one finding found by both sources\n",
                       "A DetectorScope feature and a shared substring that fire on the same documents of the same stratum are one finding. Their firing is compared on the stratum's val and test sample documents by the correlation of the two firing indicators, "
                       "pooled and after removing each class's own rate (the class-adjusted value, which does not link two concepts that merely both mark the AI documents). Pairs with at least "
                       f"{MIN_SHARED} shared documents and a class-adjusted correlation of at least {CORR} are linked, and the groups they connect become one canonical artifact. The table shows, for each threshold, what linking would do.\n",
                       md(sw, 3, index=False)])


def cleaning():
    """Part D, from cleaned/removed_strings.parquet, corpus_clean.parquet's n_removed and bow_eval.parquet (hackability.clean, clean_eval)."""
    if not have("cleaned/removed_strings.parquet", "cleaned/bow_eval.parquet"):
        return ""
    r, b = pd.read_parquet(f"{W}/cleaned/removed_strings.parquet"), pd.read_parquet(f"{W}/cleaned/bow_eval.parquet")
    c = pd.read_parquet(f"{W}/cleaned/corpus_clean.parquet", columns=["label", "n_removed"])
    t = c.groupby("label").agg(documents=("n_removed", "size"), changed=("n_removed", lambda x: int((x > 0).sum())), occurrences=("n_removed", "sum")).rename(index={0: "human", 1: "AI"})
    t["share changed"] = t.changed / t.documents
    return "\n".join(["# Part D: the cleaned corpus\n",
                       f"Every occurrence of the {len(r)} shared strings tagged artifact by the judge is removed from the documents of the stratum it was found in (all {len(c):,} documents, all splits); a space stays where two words would be glued. The groups the two judge passes disagreed on and the DetectorScope features are not removed.\n",
                       md(t.assign(documents=t.documents.map("{:,}".format), changed=t.changed.map("{:,}".format), occurrences=t.occurrences.map("{:,}".format)), 3),
                       "## What a word-level detector can still read\n",
                       "A logistic regression on word 1-2-grams, trained per dataset on train and scored on test, before and after the removal. It measures how much of the label is readable from surface strings, not how a neural detector behaves.\n",
                       md(b.set_index("dataset").rename(columns={"test_docs": "test docs", "changed_test": "share of test docs changed", "auroc_original": "AUROC original", "auroc_cleaned": "AUROC cleaned"}), 3)])


def limits():
    return """# Limits

- The detector and the SAEs saw a stratified quarter of the train split; val and test of the DetectorScope features are 20,000-document samples; one seed. The judge model writes the descriptions and tags the features and the substring groups.
- Substrings are measured against the full val and test splits, features against the samples, so their counts are not on the same footing.
- The suffix array sees byte strings, and the best 150 candidates per stratum are grouped by the documents they share.
- Domain families (`config.yaml`) decide what counts as an unrelated stratum when measuring the skew elsewhere.
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    text = "\n".join(["# Results\n", "Generated by `python -m hackability.results` from the work directory; every number is computed there.\n", corpus(), features(), substrings(), deduplication(), cleaning(), limits()])
    open(f"{OUT}/RESULTS.md", "w").write(text)
    print(len(text))


if __name__ == "__main__":
    main()
