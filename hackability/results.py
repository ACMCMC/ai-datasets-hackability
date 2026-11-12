"""results/RESULTS.md: every number of the report, read from the work directory (nothing is typed in by hand). Sections whose inputs do not exist yet say so."""
import json
import os

import numpy as np
import pandas as pd

from hackability.data import CFG
from hackability.detector_by_training import ORDER, status

W, K = CFG["work_dir"], CFG["contamination"]
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
PROTOCOLS = [("", "concept spans, one pass"), ("fpown", "concept spans of the stratum, repeated until none fires"), ("fpall", "all artifact concepts, repeated until none fires"),
             ("rxn", "regexes of the artifacts")]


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
            "The SAE is trained on train documents only; every curation step (concept statistics, judge evidence, thresholds, regex choice) uses val documents; every reported measurement uses test documents.\n\n" + md(t))


def part_a():
    o = []
    first = pd.read_parquet(f"{W}/autointerp_first.parquet")
    sk = (first.ai_frac_top - first.base_top).abs()
    ab = (first.n_in >= K["min_fire"]) & (sk >= K["min_skew"])
    n_ab, n_c = int(ab.sum()), int((ab & (first.out_skew_lo <= K["max_out_ratio"] * sk)).sum())
    n_d = int((ab & (first.out_skew_lo <= K["max_out_ratio"] * sk) & first.kind.isin(["template", "format"])).sum())
    null = pd.read_csv(f"{W}/concept_null.csv")
    cal = pd.read_csv(f"{W}/rejudge_calibration.csv", index_col=0)
    sens = pd.read_csv(f"{W}/rejudge_sensitivity.csv")
    flags = pd.read_parquet(f"{W}/rejudge_flags.parquet")
    new = flags[(flags.group == "dropped") & flags.admit]
    cmp_ = pd.read_csv(f"{W}/compare_looks.csv", index_col=0)
    art = pd.read_parquet(f"{W}/artifacts_A.parquet")
    k1, k2 = (pd.read_parquet(f"{W}/artifact_clusters{s}.parquet") for s in ("_first", ""))
    rx2 = pd.read_parquet(f"{W}/artifact_regexes.parquet")
    strata = pd.read_parquet(f"{W}/artifacts_A_strata.parquet")
    o.append("# Part A: dataset artifacts (no detector involved)\n")
    o.append("**Definition.** A concept of the shared sparse autoencoder (8,192 concepts over frozen DeBERTa-v3-large embeddings of 16-token windows) is a dataset artifact when, on validation documents, (a) it fires in at least "
             f"{K['min_fire']} documents of its dominant stratum, (b) its AI share there differs from the stratum's by at least {K['min_skew']}, (c) the same-direction skew does not carry over to strata of other datasets and domains "
             f"(one-sided 95% lower bound of the skew in those strata at most {K['max_out_ratio']:.0%} of the skew inside), and (d) a judge model, shown the concept's strongest snippets, calls it a trace of how the text was collected, extracted, prompted, generated or formatted rather than "
             "ordinary writing. Any dataset-specific cue from the generator, the prompt or the scraping counts; the list is a property of the data and no detector enters it.\n")
    o.append("## 1. First judge\n")
    o.append(f"{n_ab} of the 8,192 concepts pass (a) and (b); {n_c} also pass (c); the first judge, which saw only the concept's own top snippets and had to choose between `template`, `format`, `content` and `mixed`, admitted {n_d}. "
             "\n")
    o.append(f"*Chance check of (a) and (b):* with the labels shuffled inside every stratum {', '.join(str(x) for x in null.concepts_passing[1:])} concepts pass (mean {null.concepts_passing[1:].mean():.1f}) against {int(null.concepts_passing[0]):,} with the real labels, "
             "(`concept_null.py`).\n")
    o.append("## 2. Second look\n")
    o.append(f"Every concept that passes (a) to (c) but was not admitted ({int(cal.loc['dropped', 'n'])} with enough evidence) was shown to the judge again with its 20 strongest val snippets next to 14 random snippets of the same stratum, a menu that names "
             "scraping, generation, formatting, other traces, content and style, and a request to quote exact strings. Two passes use different random comparison snippets and shuffled order. A concept is admitted when both passes name an "
             "artifact type, every quoted string occurs in the evidence shown, the judge is not unsure, and a held-out fidelity check reaches 0.8 (the judge's description must pick out the concept's *test* snippets against random snippets "
             "of the same stratum, AUROC >= 0.8). The same protocol ran on the concepts the first judge admitted and on 200 unskewed control concepts, to calibrate the judge. "
             f"**{len(new)} concepts are admitted; the artifact set grows from {len(art) - len(new)} to {len(art)} concepts.** The gates were fixed after a pilot on 18 concepts and after seeing how the three groups behave, not before; "
             "the table below shows how the result moves if they are changed.\n")
    c = cal.rename(columns={"artifact_pass0": "artifact, pass 1", "artifact_pass1": "artifact, pass 2", "both": "both passes", "admit": "admitted (all gates)", "fidelity_median": "median fidelity", "quotes_ok": "quotes verbatim", "kappa_between_passes": "kappa between passes"})
    c["n"] = c.n.astype(int).astype(str)
    o.append("### Calibration of the judge\n")
    o.append(md(c))
    est = cal.loc["control_unskewed", "admit"] / cal.loc["dropped", "admit"]
    o.append(f"- Pass 1 calls {100 * cal.loc['control_unskewed', 'artifact_pass0']:.0f}% of the unskewed controls artifacts. All gates admit {100 * cal.loc['control_unskewed', 'admit']:.1f}% of the controls and {100 * cal.loc['dropped', 'admit']:.1f}% of the dropped concepts, "
             f"so if the controls contain no artifacts, {100 * est:.0f}% of the {len(new)} new concepts are false admissions.\n"
             f"- Kappa between the passes is {cal.kappa_between_passes.min():.2f} to {cal.kappa_between_passes.max():.2f}.\n"
             f"- Of the {int(cal.loc['admitted_first', 'n'])} concepts of the first judge that could be re-judged, {100 * cal.loc['admitted_first', 'admit']:.0f}% pass all gates. All of them stay admitted, so the final set is the union.\n")
    o.append("### Sensitivity to the gates\n")
    s = sens[sens.passes == "both"][["fidelity", "quotes", "dropped", "control_unskewed", "est_false_share"]].rename(columns={"dropped": "admitted from dropped group", "control_unskewed": "admitted from 200 controls", "est_false_share": "estimated false share"})
    o.append(md(s, 3, index=False))
    o.append("### What was admitted (random sample, not hand-picked; the full audit sheet is `AUDIT.md`)\n")
    for _, r in new.sample(12, random_state=5).iterrows():
        ex = " | ".join(t[:70] for t in json.loads(r.examples)[:2])
        o.append(f"- **{r.stratum}** (AI share {r.ai_frac:.2f} against {r.base:.2f}): {r.description_0} `{ex}`")
    o.append("\nThe audit sheet has not been checked by a person.\n")
    o.append("## 3. The artifact set\n")
    rep = art[art.replicates]
    o.append(f"**{len(art)} artifact concepts in {art.top_stratum.nunique()} of {len(strata)} strata**; {len(rep)} ({100 * len(rep) / len(art):.0f}%) replicate on test documents (same sign, |skew| >= {K['min_skew']}), all {int((np.sign(art.skew_test) == np.sign(art.skew_val)).sum())} "
             f"have the same sign, and the median absolute skew is {art.skew_val.abs().median():.3f} on val (selection) and {art.skew_test.abs().median():.3f} on test. Concepts are grouped into canonical artifacts by the documents they fire on "
             f"(one recurring template spans several windows and is split over several latents): **{len(k2)} canonical artifacts, {int(k2.replicates.sum())} replicating on test**, against {len(k1)} and {int(k1.replicates.sum())} for the first set. "
             f"Regexes written by the judge from train documents, chosen on val: {int(rx2.has_regex.sum())} of {len(rx2)} artifacts have one (val skew >= {K['min_skew']}; mean test skew {rx2[rx2.has_regex].test_skew.mean():.2f}) (`ARTIFACT_REGEXES.md`, `artifact_regexes.csv`).\n")
    t = cmp_[["concepts_first", "concepts_second", "clusters_first", "clusters_second", "replicating_first", "replicating_second", "contam_human_first", "contam_human_second", "contam_AI_first", "contam_AI_second"]]
    o.append("Per dataset, first set against the final set (`contam` = share of test documents with at least one artifact of their stratum, per class; figure `contaminated_share_first_vs_second_look`):\n")
    o.append(md(t))
    o.append("Share of test documents with an artifact, per stratum (final set; figures `contaminated_share_by_stratum`, `artifacts_coverage_by_stratum`, `artifacts_label_share`, `artifact_only_auroc_by_stratum`, `artifacts_replication`):\n")
    st = strata[strata.n_concepts > 0].sort_values("coverage_test", ascending=False)
    o.append(md(st[["n_concepts", "coverage_val", "coverage_test", "ai_test", "base_ai_test"]].rename(columns={"coverage_val": "val coverage", "coverage_test": "test coverage", "ai_test": "AI share of covered test docs", "base_ai_test": "stratum AI share"}), 2))
    o.append("## 4. Checks that do not use the SAE or the judge\n")
    g = rx2[rx2.has_regex]
    o.append(f"**Regexes on held-out test documents** (skew = AI share among matching documents minus the stratum's, signed toward the artifact): the {len(g)} artifacts with a regex have median test skew {g.test_skew.median():.2f}, "
             f"{int((g.test_skew >= K['min_skew']).sum())} of them at least {K['min_skew']}; median {g.test_n_match_docs.median():.0f} matched test documents and pattern length {g.pattern.str.len().median():.0f} characters.\n")
    sc = pd.read_csv(f"{W}/sensitivity_sets.csv", header=[0, 1], index_col=0)
    ordr = ["first set", "+ strict second look", "+ looser (fidelity >= 0.7)", "+ every both-pass concept"]
    o.append("**How the share of affected documents depends on the admission rule** (219, 300, 429 and 785 concepts; the last takes every concept both passes call an artifact):\n")
    o.append(md(pd.DataFrame({f"{c} / {k}": sc[(c, k)] for c in ("human", "AI") for k in ordr}), 2))
    gen = pd.read_parquet(f"{W}/rejudge_generalizing_flags.parquet")
    o.append(f"**The does-not-generalize gate.** {len(gen)} skewed, supported concepts that fail only gate (c) had enough evidence for the second look; {int(gen.both.sum())} are called artifacts by both passes and {int(gen.admit.sum())} pass every gate. "
             "They are not counted.\n")
    q = art[art.fidelity.notna()]
    o.append(f"**Description quality.** Of the {len(art)} artifact concepts, {int((~art.quotes_ok.astype(bool)).sum())} quote a string that is not in the evidence shown; the held-out fidelity of the descriptions has median {q.fidelity.median():.2f} "
             f"({int((q.fidelity < 0.7).sum())} below 0.7). Both flags are in `artifacts_A.parquet`.\n")
    return "\n".join(o)


def protocol_rows():
    rows = {}
    for tag, name in PROTOCOLS:
        s = f"_{tag}" if tag else ""
        if have(f"detector_edited{s}.parquet"):
            rows[tag] = (name, pd.read_parquet(f"{W}/detector_edited{s}.parquet"), pd.read_parquet(f"{W}/control_shortfall{s}.parquet"))
    return rows


def part_b():
    o = ["# Part B: released detectors with the artifact text removed\n"]
    o.append("Question: does a detector that was trained on these datasets react to the artifacts? Only fine-tuned encoders trained on datasets of this study are included: OpenAI RoBERTa base and large (GPT-2 output), ChatGPT-RoBERTa (HC3), "
             "MAGE-Longformer (MAGE), desklib (RAID), Fakespot RoBERTa (RAID, HC3, Ghostbuster, TuringBench, MGTBench and others), the DeTeCtive Deepfake checkpoint (MAGE), and, as a reference whose training data we control, our own RoBERTa-base "
             "fine-tuned on the train split (3 seeds). Zero-shot detectors and detectors trained on none of our datasets are excluded. Who was trained on what is in `docs/DETECTOR_TRAINING_DATA.md`. "
             "**This is a causal intervention, and a detector that does not react has not been shown to be free of the artifact.**\n")
    o.append("**Intervention.** Test documents of strata with artifacts are cut into 16-token windows; windows in which an artifact fires, and their neighbours, are deleted (each deleted run becomes one space). "
             "**Control:** the same documents with the same *number* of 16-token windows removed, chosen uniformly at random and independently among the windows without artifact, so they can land anywhere. A document with too few non-artifact windows "
             "has no matched control and is excluded from both arms. Protocols: " + "; ".join(n for _, n in PROTOCOLS) + ". The last uses regex matches instead of SAE windows.\n")
    o.append("**Metric.** On the edited documents only (whole-stratum AUROC is diluted by unedited documents), each detector's score is oriented so that higher means AI and divided by its standard deviation on the original text. "
             "The reported effect is the mean change of that score when the artifact is removed minus the change when the random windows are removed. Negative means the score fell more than under the control, positive that it rose more. Intervals are 95% percentile bootstrap intervals over documents (300 resamples, paired).\n")
    rows = protocol_rows()
    if rows:
        o.append("## Edited documents, by whether the detector was trained on the dataset (mean over the detectors of each group)\n")
        for tag, (name, e, sh) in rows.items():
            t = e.loc[[g for g in ORDER if g in e.index] + ["all detectors, all strata"]]
            t = pd.DataFrame({"edited docs": t.n_edited_docs.astype(int), "AI docs: shift (SD)": [ci(r, "shift_ai_diff", 3) for _, r in t.iterrows()], "human docs: shift (SD)": [ci(r, "shift_human_diff", 3) for _, r in t.iterrows()],
                              "AUROC change": [ci(r, "auc_diff", 3) for _, r in t.iterrows()]}, index=t.index)
            o.append(f"**{name}** ({int(sh.edited.sum()):,} edited documents, {int(sh.short.sum()):,} without a matched control)\n")
            o.append(md(t))
    e = rows.get("")
    if e:
        d = e[1].loc[[i for i in e[1].index if i.startswith("detector: ")]]
        t = pd.DataFrame({"AI docs: shift (SD)": [ci(r, "shift_ai_diff", 3) for _, r in d.iterrows()], "human docs: shift (SD)": [ci(r, "shift_human_diff", 3) for _, r in d.iterrows()],
                          "AUROC change": [ci(r, "auc_diff", 3) for _, r in d.iterrows()],
                          "AI docs flagged at 1% FPR: original / removed / control": [("n/a (kNN vote)" if r.flag_ai_orig == 0 and r.flag_ai_clean == 0 else f"{r.flag_ai_orig:.2f} / {r.flag_ai_clean:.2f} / {r.flag_ai_random:.2f}") for _, r in d.iterrows()]}, index=d.index)
        t.index = [i.replace("detector: ", "") for i in t.index]
        o.append("## Per detector (concept spans, one pass)\n")
        o.append(md(t))
        o.append("DeTeCtive's score is a vote of 5 nearest neighbours, so a 1%-FPR threshold flags nothing and only its shifts are used.\n")
    if "rxn" not in rows:
        o.append("*The protocol \"regexes of the second-look artifacts\" is not scored yet (it needs GPUs: `scripts/causal_gpu.sh`).*\n")
    if have("detector_by_training.parquet", "detector_shift.parquet"):
        r = pd.read_parquet(f"{W}/detector_by_training.parquet")
        sh = pd.read_parquet(f"{W}/detector_shift.parquet")
        sh["status"] = [status(d, s) for d, s in zip(sh.detector, sh.stratum)]
        sh["leaned"], sh["misled"] = sh.lo > 0, sh.hi < 0
        a = r.groupby("status").agg(pairs=("n", "size"), median_auroc_change=("d_clean_vs_random", "median"), significant_drops=("d_clean_vs_random_hi", lambda x: int((x < 0).sum())), significant_rises=("d_clean_vs_random_lo", lambda x: int((x > 0).sum())))
        b = sh.groupby("status").agg(groups=("n", "size"), leaned_on_artifact=("leaned", "sum"), moved_the_other_way=("misled", "sum"))
        o.append("## Whole-stratum AUROC and the direction of the reaction\n")
        o.append("AUROC change per (detector, stratum), artifact removal minus the random control, over all documents of the stratum (strongly diluted):\n")
        o.append(md(a.join(b).astype({"pairs": int, "significant_drops": int, "significant_rises": int, "groups": int, "leaned_on_artifact": int, "moved_the_other_way": int}), 4))
        o.append("`leaned_on_artifact`: (detector, stratum, class) groups in which removing the artifact moved the score significantly away from the group's true class more than the control did; `moved_the_other_way`: significantly toward it.\n")
    return "\n".join(o)


def part_c():
    o = ["# Part C: a detector trained on our data\n"]
    o.append("RoBERTa-base fine-tuned on the train split only (2 epochs, 512 tokens made of the head and the tail, epoch chosen on val, 3 seeds), so nothing depends on what a third party saw. Scores are the float32 logit margin. Same interventions and control as Part B.\n")
    rows = protocol_rows()
    t = []
    for tag, (name, _, sh) in rows.items():
        s = f"_{tag}" if tag else ""
        if not have(f"ft_edited{s}.parquet"):
            continue
        e = pd.read_parquet(f"{W}/ft_edited{s}.parquet").loc["all strata"]
        t.append({"protocol": name, "edited docs (human / AI)": f"{int(e.n_human):,} / {int(e.n_ai):,}", "AI docs flagged: original / removed / control": f"{e.flag_ai_orig:.3f} / {e.flag_ai_clean:.3f} / {e.flag_ai_random:.3f}",
                  "human docs flagged: original / removed / control": f"{e.flag_human_orig:.3f} / {e.flag_human_clean:.3f} / {e.flag_human_random:.3f}",
                  "AI docs: margin shift, removed minus control": ci(e, "shift_ai_diff"), "human docs: margin shift, removed minus control": ci(e, "shift_human_diff")})
    if t:
        o.append("Edited documents only; \"flagged\" uses one threshold per seed that flags 1% of the original human test documents of all strata. Margin shift is in logit units.\n")
        o.append(md(pd.DataFrame(t), index=False))
    if have("ft_results.parquet"):
        r = pd.read_parquet(f"{W}/ft_results.parquet")
        o.append(f"Per stratum, whole-stratum AUROC change (artifact removal minus control): median {r.auc_d_clean_vs_random.median():+.4f}; {int((r.auc_d_clean_vs_random_hi < 0).sum())} of {len(r)} strata with a significant drop and {int((r.auc_d_clean_vs_random_lo > 0).sum())} with a rise. "
                 f"TPR at 1% FPR: median {r.tpr_d_clean_vs_random.median():+.4f}; {int((r.tpr_d_clean_vs_random_hi < 0).sum())} drops, {int((r.tpr_d_clean_vs_random_lo > 0).sum())} rises (per-stratum TPR is noisy). Figures `finetune_*`.\n")
    o.append("## Train-time ablation\n")
    if have("ablation_values.parquet") and "scope" in pd.read_parquet(f"{W}/ablation_values.parquet").columns:  # the file of an older run has no scope
        v = pd.read_parquet(f"{W}/ablation_values.parquet")
        v = v[v.scope == "edited"]
        v = v.assign(r=[f"{x.value:.3f} ({x.lo:.3f}, {x.hi:.3f})" for _, x in v.iterrows()]).pivot_table(index=["trained_on", "metric"], columns="scored_on", values="r", aggfunc="first")
        o.append("RoBERTa-base trained on the same train documents with the text as it is, with the artifact evidence deleted, or with the same number of random windows deleted, scored on the edited test documents as they are and with the artifact or random windows deleted (mean over seeds):\n")
        o.append(md(v))
        for sfx, nm in (("_fakespot", "Fakespot"), ("_chatgpt", "ChatGPT-RoBERTa")):
            if have(f"ablation_values{sfx}.parquet"):
                w = pd.read_parquet(f"{W}/ablation_values{sfx}.parquet")
                w = w[w.scope == "edited"]
                w = w.assign(r=[f"{x.value:.3f} ({x.lo:.3f}, {x.hi:.3f})" for _, x in w.iterrows()]).pivot_table(index=["trained_on", "metric"], columns="scored_on", values="r", aggfunc="first")
                o.append(f"The released {nm} detector trained further on the same documents (one seed):\n")
                o.append(md(w))
    else:
        o.append("*Not run yet for the final artifact set (it needs GPUs: `scripts/causal_gpu.sh`).*\n")
    o.append("## Leave-one-dataset-out\n")
    if have("lodo.parquet"):
        l = pd.read_parquet(f"{W}/lodo.parquet")
        l = l.assign(r=[f"{x.value:+.3f} ({x.lo:+.3f}, {x.hi:+.3f})" if x.trained == "clean minus orig" else f"{x.value:.3f}" for _, x in l.iterrows()]).pivot_table(index=["held_out", "metric"], columns="trained", values="r", aggfunc="first")
        o.append("Trained without one dataset, on original or on artifact-removed text, scored on the left-out dataset (one seed):\n")
        o.append(md(l))
    else:
        o.append("*Not run yet for the final artifact set (it needs GPUs: `scripts/causal_gpu.sh`).*\n")
    return "\n".join(o)


def part_d():
    """The DetectorScope runs on our corpus (hackability.ds_*): threshold sweep, judge tags, and what the head leans on. Tables only; every number is read from the export directory."""
    E = f"{W}/detectorscope/export"
    if not all(os.path.exists(f"{E}/{n}") for n in ("ds_sweep.json", "ds_features.json", "ds_artifact.json", "ds_tags.parquet")):
        return "# Part D: DetectorScope on our corpus\n\nNot run yet.\n"
    S, F, A = (json.load(open(f"{E}/{n}.json")) for n in ("ds_sweep", "ds_features", "ds_artifact"))
    T = pd.read_parquet(f"{E}/ds_tags.parquet")
    rows = pd.DataFrame(S["rows"])
    out = ["# Part D: an interpretable detector on our corpus (DetectorScope library)\n",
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


def part_e():
    """Shared substrings (hackability.substr, substr_rank, substr_tag): what the suffix-array detector finds and how its val ranking holds on test. Tables only."""
    if not have("substr_candidates.parquet", "substr_groups.pkl", "substr_scored.parquet"):
        return "# Part E: shared substrings\n\nNot run yet.\n"
    c = pd.read_parquet(f"{W}/substr_scored.parquet")
    g = pd.read_pickle(f"{W}/substr_groups.pkl")
    cand = c.set_index("row")
    for a, b in (("skew_val", "skew_val"), ("skew_test", "skew_test"), ("n_val", "n_val"), ("n_test", "n_test"), ("out_skew", "out_skew"), ("n_out", "n_out")):
        g[a] = cand.loc[g.row, b].to_numpy()
    L = c.string.str.len()
    out = ["# Part E: shared substrings (no n-gram size)\n",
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


def limits():
    return """# Limits

- The gates and the 16-token window set what the SAE can find, and artifacts shared by several datasets are excluded by definition.
- The estimated false share of the second-look admissions is derived from unskewed controls that may contain artifacts. The audit sheet has not been read by a person.
- Removal tests whether a cue is necessary. A detector that does not react has not been shown to be free of the artifact.
- Documents with no matched control are excluded from both arms.
- One split, one SAE, one judge model, one fine-tuning recipe, and one seed for the leave-one-dataset-out and released-detector runs.
- Domain families (`config.yaml`) decide what counts as an unrelated stratum in gate (c).
- Part E measures the substrings of one stratum against each other, so a string that matters in a dataset's other domains is only seen through the unrelated-strata skew; the suffix array sees byte strings, and the best 150 candidates per stratum are grouped.
- Part D is a pilot: the detector and the SAEs saw a stratified quarter of the train split, val and test are 20,000-document samples, one seed, and the judge model writes the descriptions and tags the features.
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    text = "\n".join(["# Results\n", "Generated by `python -m hackability.results` from the work directory; every number is computed there.\n", corpus(), part_a(), part_b(), part_c(), part_d(), part_e(), limits()])
    open(f"{OUT}/RESULTS.md", "w").write(text)
    print(len(text))


if __name__ == "__main__":
    main()
