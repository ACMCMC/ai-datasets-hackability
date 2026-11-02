import glob

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from hackability.data import CFG, SUF

W, A = CFG["work_dir"], CFG["detector_analysis"]
# strata in the datasets each detector reports on (own paper / model card); others are "benchmarked" or controls
REPORTED = {"mage-longformer": ["mage/"], "desklib": ["raid/"],
            "openai-roberta-base": ["gpt2output/"], "openai-roberta-large": ["gpt2output/"], "chatgpt-roberta": ["hc3/"],
            "detective": ["m4/", "mage/", "turingbench/", "outfox/"]}


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def cond_auc(y, v, m, i=None):
    """AUROC under a keep-mask (1-D) or the mean over several keep-masks (2-D); i = bootstrap resample indices."""
    i = np.arange(len(y)) if i is None else i
    if m.ndim == 1:
        m = m[None]
    return np.nanmean([auc(y[i][r[i]], v[i][r[i]]) for r in m])


def conditions(g, rng):
    """Score vectors per condition for one stratum (rows = docs); NaN-masked rows are excluded."""
    y = g.label.to_numpy()
    hit = g.hit.to_numpy()
    keep_rand = np.ones((A["n_random"], len(g)), bool)
    for r in keep_rand:  # control for filtering: drop as many random docs of the same class as were dropped for the artifact
        for c in (0, 1):
            k = int((hit & (y == c)).sum())
            if k:
                r[rng.choice(np.flatnonzero(y == c), size=k, replace=False)] = False
    return y, {"orig": (g.orig.to_numpy(), np.ones(len(g), bool)),
               "filtered": (g.orig.to_numpy(), ~hit),
               "random_filtered": (g.orig.to_numpy(), keep_rand),
               "clean": (np.where(hit, g.clean, g.orig), np.ones(len(g), bool)),
               "random_span": (np.where(hit, g.random, g.orig), np.ones(len(g), bool))}


def load_eval():
    """Evaluation documents. Two exclusions, applied to every condition so comparisons stay paired: a document whose cleaned text is empty (nothing left to score), and an edited document
    whose random control could not be fully placed (no room for contiguous runs of the artifact deletion's lengths that avoid the artifact cells)."""
    path = f"{W}/eval_sets{SUF}.parquet"
    extra = [c for c in ("n_removed", "n_removed_random") if c in pd.read_parquet(path).columns]
    ev = pd.read_parquet(path, columns=["doc", "stratum", "label", "hit", "text_clean"] + extra).set_index("doc")
    empty = ev.text_clean.str.replace(r"\s", "", regex=True).str.len() < 20
    short = ev.hit & (ev.n_removed_random < ev.n_removed) if extra else pd.Series(False, index=ev.index)
    drop = ev.assign(empty=empty, short=short).groupby("stratum").agg(n=("hit", "size"), edited=("hit", "sum"), empty=("empty", "sum"), short=("short", "sum"))
    drop.to_parquet(f"{W}/control_shortfall{SUF}.parquet")
    print(f"excluded {int(empty.sum())} empty and {int(short.sum())} incompletely controlled documents of {len(ev)} ({int(ev.hit.sum())} edited)", flush=True)
    return ev[~(empty | short)].drop(columns=["text_clean"] + extra)


def main():
    rows = []
    ev = load_eval()
    rng = np.random.default_rng(CFG["seed"])
    for det in sorted({p.split("/")[-1].rsplit("_", 1)[0] for p in glob.glob(f"{W}/scores{SUF}/*.parquet") if "/ftv-" not in p}):
        s = pd.concat(pd.read_parquet(p) for p in glob.glob(f"{W}/scores{SUF}/{det}_*.parquet"))
        p = s.pivot(index="doc", columns="cond", values="score").reindex(ev.index)
        d = ev.join(p)
        for stratum, g in d.groupby("stratum"):
            y, cond = conditions(g.assign(clean=g.get("clean"), random=g.get("random")), rng)
            point = {c: cond_auc(y, v, m) for c, (v, m) in cond.items()}
            boots = {c: [] for c in cond}
            for _ in range(A["n_boot"]):
                i = rng.integers(len(g), size=len(g))
                for c, (v, m) in cond.items():
                    boots[c].append(cond_auc(y, v, m, i))
            b = {c: np.array(v) for c, v in boots.items()}
            lo = lambda x: np.nanpercentile(x, 2.5)
            hi = lambda x: np.nanpercentile(x, 97.5)
            r = {"detector": det, "stratum": stratum, "n": len(g), "n_hit": int(g.hit.sum()),
                 "reported": any(stratum.startswith(x) for x in REPORTED.get(det, []))}
            for c in cond:
                r[f"auc_{c}"] = point[c]
                r[f"auc_{c}_lo"], r[f"auc_{c}_hi"] = lo(b[c]), hi(b[c])
            for name, (x, z) in {"d_clean": ("clean", "orig"), "d_random_span": ("random_span", "orig"), "d_filtered": ("filtered", "orig"),
                                 "d_random_filtered": ("random_filtered", "orig"), "d_clean_vs_random": ("clean", "random_span"),
                                 "d_filtered_vs_random": ("filtered", "random_filtered")}.items():
                delta = b[x] - b[z]
                r[name] = point[x] - point[z]
                r[name + "_lo"], r[name + "_hi"] = lo(delta), hi(delta)
            rows.append(r)
        print(det, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(f"{W}/detector_results{SUF}.parquet")
    pd.set_option("display.width", 250)
    cols = ["detector", "stratum", "auc_orig", "auc_clean", "auc_random_span", "d_clean_vs_random", "d_clean_vs_random_lo", "d_clean_vs_random_hi", "auc_filtered", "auc_random_filtered"]
    print(out[cols].round(3).to_string())


if __name__ == "__main__":
    main()
