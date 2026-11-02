import re

import numpy as np
import pandas as pd
import torch

from hackability.concepts import strata_of
from hackability.contamination import candidates
from hackability.data import CFG, SETSUF
from hackability.plots import AQUA, BLUE, DEEP, GREY, plt, save, wilson
from hackability.split import load as load_split

W, K = CFG["work_dir"], CFG["contamination"]
rng = np.random.default_rng(CFG["seed"])


def boot_mean(v, n=1000):
    m = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(n)]
    return v.mean(), *np.percentile(m, [2.5, 97.5])


def main():
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "dataset", "domain", "label"])
    st, sp = strata_of(docs), load_split()
    stats = pd.read_parquet(f"{W}/autointerp{SETSUF}.parquet")
    pooled = torch.load(f"{W}/activations.pt", weights_only=False)["pooled"].float()
    fired, y, code = (pooled > 0).numpy(), docs.label.to_numpy(), st.cat.codes.to_numpy()
    cand, _ = candidates(docs, st, stats)
    names = list(st.cat.categories)

    # Part A artifact list: selected on val; the *_te columns are the held-out measurement on test documents
    t = cand.copy()
    t["skew_val"] = t.ai_frac_top - t.base_top
    t["skew_test"] = np.where(t.n_in_te > 0, t.ai_frac_top_te - t.base_top_te, np.nan)
    same = (t.n_in_te > 0) & (np.sign(t.skew_test) == np.sign(t.skew_val))
    t["replicates"] = same & (t.skew_test.abs() >= K["min_skew"])
    t[["top_stratum", "n_in", "ai_frac_top", "skew_val", "out_skew", "out_skew_lo", "n_out", "n_in_te", "ai_frac_top_te", "skew_test", "out_skew_te", "replicates",
       "entropy", "kind", "fidelity", "quotes_ok", "description", "examples"]].to_parquet(f"{W}/artifacts_A{SETSUF}.parquet")
    t.reset_index().to_csv(f"{W}/artifacts_A{SETSUF}.csv", index=False)
    rep = {"n": len(t), "replicate": int(t.replicates.sum()), "same_sign": int(same.sum()), "no_test_docs": int((t.n_in_te == 0).sum()),
           "median_abs_skew_val": round(float(t.skew_val.abs().median()), 3), "median_abs_skew_test": round(float(t.skew_test.abs().median()), 3)}

    # per stratum, measured on test documents (val shown for comparison)
    rows = []
    for s, name in enumerate(names):
        cs = t.index[t.top_stratum == name].to_numpy()
        r = {"stratum": name, "n_concepts": len(cs)}
        for k, j in (("val", 1), ("test", 2)):
            m = (code == s) & (sp == j)
            hit = fired[:, cs].any(1) & m if len(cs) else np.zeros(len(docs), bool)
            n, h = int(m.sum()), int(hit.sum())
            r.update({f"n_{k}": n, f"covered_{k}": h, f"coverage_{k}": h / n, f"base_ai_{k}": float(y[m].mean())})
            r[f"cov_lo_{k}"], r[f"cov_hi_{k}"] = wilson(h, n) if h else (0.0, 0.0)
            if h >= 20:
                r[f"ai_{k}"], r[f"ai_lo_{k}"], r[f"ai_hi_{k}"] = boot_mean(y[hit].astype(float))
        rows.append(r)
    s = pd.DataFrame(rows).set_index("stratum")
    s.to_parquet(f"{W}/artifacts_A_strata{SETSUF}.parquet")

    # sensitivity on val: artifact concepts per (min skew, max out skew)
    b = stats[stats.n_in >= K["min_fire"]].copy()
    b["sk"] = (b.ai_frac_top - b.base_top).abs()
    kind = b.kind.isin(["template", "format"])
    grid = pd.DataFrame({o: {sk: int(((b.sk >= sk) & (b.out_skew_lo <= o * b.sk) & kind).sum()) for sk in (0.15, 0.25, 0.4)} for o in (0.0, 0.25, 0.5, 0.75, 1.0)})
    grid.index.name, grid.columns.name = "min_skew", "max_out_ratio"
    print(rep, "\n", grid.to_string(), "\n",
          s[s.n_concepts > 0][["n_concepts", "coverage_val", "coverage_test", "ai_val", "ai_test", "base_ai_test"]].round(3).to_string())

    if SETSUF:  # the first set is only compared with the final one; its figures are not drawn
        return
    cov = s[s.n_concepts > 0].sort_values("coverage_test")
    fig, ax = plt.subplots(figsize=(3.4, 4.0))
    y_ = np.arange(len(cov))
    ax.barh(y_, cov.coverage_test, color=BLUE, height=0.65)
    ax.errorbar(cov.coverage_test, y_, xerr=[cov.coverage_test - cov.cov_lo_test, cov.cov_hi_test - cov.coverage_test], fmt="none", ecolor="black", elinewidth=0.5)
    ax.set_yticks(y_, cov.index, fontsize=5.5)
    ax.set_xlabel("share of test documents with an artifact")
    save(fig, "artifacts_coverage_by_stratum", "Share of each dataset/domain stratum's held-out test documents in which at least one of its artifact concepts fires. Artifact concepts "
         "(Part A, no detector involved) were selected on val documents only: they separate AI from human text inside their stratum (|AI share - stratum base rate| >= 0.25 over "
         ">= 20 firing val documents), their skew does not carry over to strata sharing neither their dataset nor their domain (one-sided 95% lower bound of the "
         "same-direction skew <= 0.1), and the autointerp judge classes them as template or format. The SAE was trained on train documents only. Strata with no artifact "
         "concept are omitted. Error bars: 95% Wilson score intervals.\n" + cov[["n_test", "n_concepts", "covered_test", "coverage_test", "coverage_val"]].round(3).to_string())

    lab = s[s.ai_test.notna()].sort_values("ai_test")
    fig, ax = plt.subplots(figsize=(3.4, 3.8))
    y_ = np.arange(len(lab))
    ax.errorbar(lab.ai_test, y_, xerr=[lab.ai_test - lab.ai_lo_test, lab.ai_hi_test - lab.ai_test], fmt="o", color=DEEP, ms=3, elinewidth=0.6)
    ax.scatter(lab.base_ai_test, y_, marker="|", s=40, color=GREY, zorder=0)
    ax.set_yticks(y_, lab.index, fontsize=5.5)
    ax.set_xlabel("AI share of artifact documents, test")
    ax.set_xlim(0, 1)
    save(fig, "artifacts_label_share", "AI-generated share among the held-out test documents covered by a stratum's artifact concepts (dots) against the stratum's overall test AI share "
         "(grey ticks). Strata with at least 20 covered test documents. Error bars: 95% percentile bootstrap intervals over documents (1,000 resamples).\n"
         + lab[["covered_test", "ai_test", "ai_lo_test", "ai_hi_test", "base_ai_test"]].round(3).to_string())

    r = t[t.n_in_te > 0]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([-0.7, 0.7], [-0.7, 0.7], color=GREY, lw=0.6)
    ax.axhline(0, color=GREY, lw=0.4)
    ax.axvline(0, color=GREY, lw=0.4)
    ax.scatter(r.skew_val[r.replicates], r.skew_test[r.replicates], s=6, color=BLUE, linewidths=0)
    ax.scatter(r.skew_val[~r.replicates], r.skew_test[~r.replicates], s=6, color=AQUA, linewidths=0)
    ax.set_xlabel("skew inside stratum, val (selection)")
    ax.set_ylabel("skew inside stratum, test (held out)")
    save(fig, "artifacts_replication", "Each point is one artifact concept: its AI-versus-human skew inside its dominant stratum on val documents, where it was selected, against the same "
         "quantity on held-out test documents. Skew is the AI share among firing documents minus the stratum's AI share. Dark blue: replicates on test (same direction and "
         "|skew| >= 0.25); light blue: does not. The diagonal is perfect replication. Concepts that never fire in test documents are omitted. Selection on val biases "
         "val skews upward, so points are expected to fall slightly toward zero on test. Descriptive, no confidence interval.\n" + str(rep))


if __name__ == "__main__":
    main()
