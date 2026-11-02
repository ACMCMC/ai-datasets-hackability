import numpy as np
import pandas as pd
import torch

from hackability.concepts import strata_of
from hackability.data import CFG, SETSUF
from hackability.split import load as load_split

W, K = CFG["work_dir"], CFG["contamination"]


def candidates(docs, st, stats, artifacts_only=True):
    """Dataset artifact (no detector involved), selected on val statistics only: label-skewed inside its dominant stratum AND that skew does not carry
    over to unrelated strata (different dataset and domain) where the concept fires (rejected only when the one-sided 95% lower bound of the same-direction skew
    exceeds that fraction of the skew inside, i.e. we are confident it generalizes) AND enough firing documents in the dominant stratum; with artifacts_only, also judged by the autointerp LLM to respond
    to a template/format artifact, not to ordinary content."""
    val = load_split() == 1
    base = docs[val].groupby(st[val], observed=True).label.mean()
    skew = (stats.ai_frac_top - stats.base_top).abs()
    cand = stats[(stats.n_in >= K["min_fire"]) & (skew >= K["min_skew"]) & (stats.out_skew_lo <= K["max_out_ratio"] * skew)].sort_values("entropy")
    if artifacts_only:
        kind = stats.kind if "kind" in stats else pd.read_parquet(f"{W}/autointerp{SETSUF}.parquet", columns=["kind"]).kind
        cand = cand[cand.index.map(kind).isin(["template", "format"])]
    return cand, base


def main():
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st = strata_of(docs)
    stats = pd.read_parquet(f"{W}/concept_stats.parquet")
    fired = (torch.load(f"{W}/activations.pt", weights_only=False)["pooled"] > 0).numpy()
    cand, _ = candidates(docs, st, stats)
    sp = load_split()
    rows = []
    for s in st.cat.categories:
        m = (st == s).to_numpy()
        cs = cand[cand.top_stratum == s].index.to_numpy()
        r = {"stratum": s, "dataset": s.split("/")[0], "n_concepts": len(cs)}
        for name, k in (("val", 1), ("test", 2)):
            mk = m & (sp == k)
            hit = fired[:, cs].any(1) & mk if len(cs) else np.zeros(len(docs), bool)
            r.update({f"n_docs_{name}": int(mk.sum()), f"n_hit_{name}": int(hit.sum()), f"coverage_{name}": hit.sum() / mk.sum(),
                      f"ai_frac_hit_{name}": docs.label[hit].mean() if hit.any() else np.nan, f"base_ai_{name}": docs.label[mk].mean()})
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_parquet(f"{W}/contamination_strata.parquet")
    d = out.groupby("dataset").apply(lambda g: pd.Series({
        "strata": len(g), "contaminated_strata": int((g.coverage_test >= K["min_cover"]).sum()), "n_concepts": g.n_concepts.sum(),
        "doc_coverage_test": g.n_hit_test.sum() / g.n_docs_test.sum(), "max_stratum_coverage_test": g.coverage_test.max()}), include_groups=False)
    d.sort_values("doc_coverage_test", ascending=False).to_parquet(f"{W}/contamination_datasets.parquet")
    pd.set_option("display.width", 220)
    print(out[out.n_concepts > 0].sort_values("coverage_test", ascending=False).round(3).to_string())
    print(d.sort_values("doc_coverage_test", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
