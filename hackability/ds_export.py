"""Data of the explorer's interpretable-detector tab, from the DetectorScope runs (run it with the DetectorScope venv, `$W/ds-venv/bin/python -m hackability.ds_export`; it reads the library's own caches and head files):
the threshold sweep (every tau of the paper's grid: AUROC, accuracy and recall at a fixed false-positive rate on the test sample, features the head may use and the ones that are active per document, AUROC per dataset) and one row per described
feature (description, simulation score, log odds ratio, how often it fires in human and AI test documents, and the weight the head gives it at every tau). Everything about documents is measured on the test sample."""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from detectorscope.data.cache import LayerStack
from detectorscope.model.detectors.heads.logreg import LogRegHead

W = os.environ["W"]
D = f"{W}/detectorscope"
OUT = f"{D}/export"
LAYERS = [7, 13, 17, 22]
TAUS = [round(0.05 * i, 2) for i in range(20)]
PAPER = {"main": 0.7, "default": 0.85}  # the threshold of the paper's main tables and the default of the released detectors


def main():
    os.makedirs(OUT, exist_ok=True)
    X = LayerStack.open(f"{D}/act_test/mmap").to_scipy().tocsr()
    meta = pd.read_parquet(f"{D}/ours_test_parquet/train.parquet", columns=["doc", "model"])
    samples = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"]).iloc[meta.doc.to_numpy()].reset_index(drop=True)
    y = samples.label.to_numpy()
    assert (y == (meta.model != "human").to_numpy()).all() and X.shape[0] == len(y)
    d_sae = X.shape[1] // len(LAYERS)

    heads = [LogRegHead(f"{D}/heads/logreg_tau{t:.2f}.pkl") for t in TAUS]
    Weff = np.stack([(h._weight * h.interp_mask).numpy() for h in heads], 1).astype(np.float32)  # [dim, taus]
    bias = np.array([float(h.detector.bias.detach()) for h in heads])
    logits = np.asarray(X @ Weff) + bias
    Xb = X.copy()
    Xb.data[:] = 1
    active = np.asarray(Xb @ (Weff != 0).astype(np.float32)).mean(0)

    ev = {t: json.load(open(f"{D}/eval/test_tau{t:.2f}.json"))["all"] for t in TAUS}
    rows = []
    for i, t in enumerate(TAUS):
        per = {k: round(float(roc_auc_score(y[m], logits[m, i])), 4) for k in sorted(samples.dataset.unique()) if len(set(y[m := (samples.dataset == k).to_numpy()])) == 2}
        rows.append({"tau": t, "n_usable": int(heads[i].interp_mask.sum()), "n_weighted": int((Weff[:, i] != 0).sum()), "active": round(float(active[i]), 2),
                     **{k: round(float(ev[t][k]), 4) for k in ("auroc", "accuracy", "recall_at_5_fpr", "recall_at_1_fpr")}, "auroc_check": round(float(roc_auc_score(y, logits[:, i])), 4), "per_dataset": per})
    ds = samples.groupby("dataset").agg(n=("label", "size"), ai=("label", "mean")).round(4)
    json.dump({"taus": TAUS, "paper": PAPER, "n_test": int(len(y)), "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum()), "datasets": [{"name": k, "n": int(r.n), "ai": float(r.ai)} for k, r in ds.iterrows()], "rows": rows},
              open(f"{OUT}/ds_sweep.json", "w"), separators=(",", ":"), allow_nan=False)

    fire_h = np.asarray(Xb[y == 0].sum(0)).ravel()
    fire_a = np.asarray(Xb[y == 1].sum(0)).ravel()
    desc = pd.read_parquet(f"{D}/descriptions.parquet")
    long = {}
    for L in LAYERS:
        for line in open(f"{D}/act_train/layer{L}_qwen_feature_results.jsonl"):
            r = json.loads(line)
            long[(L, int(r["feature_index"]))] = r["description"] if isinstance(r["description"], dict) else {"terse": str(r["description"])}
    cols = {k: [] for k in ("layer", "feature", "terse", "long", "score", "lor", "density", "fire_h", "fire_ai", "weights")}
    for r in desc.itertuples():
        g = LAYERS.index(r.layer) * d_sae + r.feat
        dd = long[(r.layer, r.feat)]
        for k, v in (("layer", r.layer), ("feature", r.feat), ("terse", dd.get("terse", "")), ("long", dd.get("long", "")), ("score", None if r.rho != r.rho else round(float(r.rho), 4)),
                     ("lor", round(float(r.lor), 3)), ("density", round(float(r.dens), 4)), ("fire_h", int(fire_h[g])), ("fire_ai", int(fire_a[g])), ("weights", [float(f"{w:.5g}") for w in Weff[g]])):
            cols[k].append(v)
    json.dump(cols, open(f"{OUT}/ds_features.json", "w"), separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    print("sweep", len(rows), "features", len(desc), "max |auroc - evaluate's|", max(abs(r["auroc"] - r["auroc_check"]) for r in rows))


if __name__ == "__main__":
    main()
