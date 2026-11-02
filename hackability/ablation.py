import glob

import numpy as np
import pandas as pd

from hackability.data import CFG
from hackability.detector_analysis import auc, load_eval

import os

W, A = CFG["work_dir"], CFG["detector_analysis"]
SUFFIX = os.environ.get("ABL_SUFFIX", "")  # e.g. _fakespot: the same ablation starting from a released detector
VARIANTS = ["orig", "clean", "random"]


def main():
    """Train-time ablation. RoBERTa-base trained on the same train documents with (orig) the text as is, (clean) the artifact evidence deleted, (random) the matched random windows deleted. Every model is scored
    on the test documents as they are and with the artifact evidence or the random windows deleted. If a model learned the artifacts as shortcuts, it loses on the cleaned text and the model trained on
    cleaned text does not."""
    ev = load_eval()
    y, h = ev.label.to_numpy(), ev.hit.to_numpy()
    seeds = sorted({p.split("/")[-1].split("-s")[1].split("_")[0] for p in glob.glob(f"{W}/scores/ftv-orig{SUFFIX}-s*_*.parquet")})
    S = {}
    for v in VARIANTS:
        for sd in seeds:
            fs = glob.glob(f"{W}/scores/ftv-{v}{SUFFIX}-s{sd}_*.parquet")
            if not fs:
                continue
            s = pd.concat(pd.read_parquet(p) for p in fs).pivot(index="doc", columns="cond", values="score").reindex(ev.index)
            S[(v, sd)] = {"orig": s.orig.to_numpy(), "clean": np.where(h, s.clean, s.orig), "random": np.where(h, s.random, s.orig)}
    have = sorted(S)
    print("models", have)
    rng = np.random.default_rng(CFG["seed"])
    texts = ["orig", "clean", "random"]

    def stats(idx):
        r = {}
        for v in VARIANTS:
            ms = [S[k] for k in have if k[0] == v]
            if not ms:
                continue
            for t in texts:
                for scope, mask in (("all", np.ones(len(y), bool)), ("edited", h)):
                    m = mask[idx]
                    ii = idx[m]
                    ys = y[ii]
                    vals_auc, vals_tpr = [], []
                    for q in ms:
                        thr = np.quantile(q["orig"][idx][y[idx] == 0], 0.99)  # 1% FPR on the original human documents of all strata
                        sc = q[t][ii]
                        vals_auc.append(auc(ys, sc))
                        vals_tpr.append(float((sc[ys == 1] > thr).mean()))
                    r[f"{v}|{t}|{scope}|auc"], r[f"{v}|{t}|{scope}|tpr"] = np.mean(vals_auc), np.mean(vals_tpr)
        return r
    idx0 = np.arange(len(y))
    point = stats(idx0)
    boots = pd.DataFrame([stats(rng.integers(len(y), size=len(y))) for _ in range(A["n_boot"])])
    rows = []
    for k, val in point.items():
        v, t, scope, m = k.split("|")
        rows.append({"trained_on": v, "scored_on": t, "scope": scope, "metric": m, "value": val, "lo": boots[k].quantile(0.025), "hi": boots[k].quantile(0.975), "n_models": sum(1 for q in have if q[0] == v)})
    out = pd.DataFrame(rows)
    # the quantities the claim rests on: loss from deleting the artifact, minus loss from deleting random windows, per training variant
    drows = []
    for v in VARIANTS:
        for scope in ("all", "edited"):
            for m in ("auc", "tpr"):
                a, b, c = (f"{v}|{t}|{scope}|{m}" for t in ("orig", "clean", "random"))
                if a not in point:
                    continue
                for name, (x, z) in {"artifact removed vs original": (b, a), "random removed vs original": (c, a), "artifact vs random": (b, c)}.items():
                    d = boots[x] - boots[z]
                    drows.append({"trained_on": v, "scope": scope, "metric": m, "contrast": name, "value": point[x] - point[z], "lo": d.quantile(0.025), "hi": d.quantile(0.975)})
    # cross: the cleaned-text-trained model against the original-text-trained model, scored on the same texts
    for scope in ("all", "edited"):
        for m in ("auc", "tpr"):
            for t in texts:
                a, b = f"clean|{t}|{scope}|{m}", f"orig|{t}|{scope}|{m}"
                if a in point and b in point:
                    d = boots[a] - boots[b]
                    drows.append({"trained_on": "clean minus orig", "scope": scope, "metric": m, "contrast": f"scored on {t} text", "value": point[a] - point[b], "lo": d.quantile(0.025), "hi": d.quantile(0.975)})
    dd = pd.DataFrame(drows)
    out.to_parquet(f"{W}/ablation_values{SUFFIX}.parquet")
    dd.to_parquet(f"{W}/ablation_contrasts{SUFFIX}.parquet")
    pd.set_option("display.width", 250)
    print(out.round(4).to_string())
    print(dd.round(4).to_string())


if __name__ == "__main__":
    main()
