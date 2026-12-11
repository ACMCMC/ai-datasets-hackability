"""Round 4 filters of the DetectorScope features, on every val document (replication recorded on test). A feature is eligible when it fires in at least min_fire_rate of the documents and in min_per_class documents of each class.
Filter 1 (skewed): |skew| >= min_skew in its dominant stratum, the stratum with the highest firing rate; skew = P(AI | feature, stratum) - P(AI | stratum).
Filter 2 (concentrated): the strata that hold half of its activations (firing rate of each stratum, divided by the sum of the rates) are at most the median count over the eligible skewed features.
Likely artifact = eligible and both filters. Also stored: the skew over the whole split (skew_global_val, skew_global_test). Needs no GPU: the activation caches are plain npy arrays. Run: python -m hackability.ds_filters [--suffix _20k]"""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from transformers import HfArgumentParser

from hackability.data import CFG
from hackability.ds_artifacts import D, D_SAE, LAYERS, W
from hackability.skew import strata_of

K = CFG["filters"]


# --- Arguments ---
@dataclass
class Arguments:
    suffix: str = field(default="", metadata={"help": "Suffix of the caches: _20k reads the first 20k samples"})


def fired(split, desc, suffix):
    # one sparse boolean block per layer, only the described features, back in the row order of desc
    blocks, order = [], []
    for layer in LAYERS:
        rows = np.where(desc.layer.to_numpy() == layer)[0]
        crow, col, val, shape = (np.load(f"{D}/act_{split}{suffix}/mmap/layer{layer}.{k}.npy") for k in ("crow", "col", "val", "shape"))
        x = sp.csr_matrix((val, col, crow), shape=tuple(int(v) for v in shape))[:, desc.feat.to_numpy()[rows]]
        blocks.append((x > 0).astype(np.float32))
        order.append(rows)
    return sp.hstack(blocks, format="csr")[:, np.argsort(np.concatenate(order))]


def strata_counts(split, desc, samples, cats, suffix):
    doc = pd.read_parquet(f"{D}/ours_{split}_parquet{suffix}/train.parquet", columns=["doc"]).doc.to_numpy()
    s = samples.iloc[doc]
    code = pd.Categorical(strata_of(s).astype(str), categories=cats).codes
    y = s.label.to_numpy().astype(np.float32)
    onehot = sp.csr_matrix((np.ones(len(code), dtype=np.float32), (np.arange(len(code)), code)), shape=(len(code), len(cats)))
    x = fired(split=split, desc=desc, suffix=suffix)
    size = np.asarray(onehot.sum(0)).ravel()
    return {
        "n_docs": len(code), "size": size, "base": (onehot.T @ y) / size,
        "fire": (onehot.T @ x).toarray(), "ai": (onehot.multiply(y[:, None]).T @ x).toarray(),
    }


def skew_in(counts, top):
    cols = np.arange(len(top))
    n_in = counts["fire"][top, cols]
    return n_in, np.where(n_in > 0, counts["ai"][top, cols] / np.maximum(n_in, 1) - counts["base"][top], np.nan)


def skew_global(counts):
    # the skew over the whole split, whatever the stratum: P(AI | feature) - P(AI)
    n_fire = counts["fire"].sum(0)
    return np.where(n_fire > 0, counts["ai"].sum(0) / np.maximum(n_fire, 1) - (counts["base"] * counts["size"]).sum() / counts["n_docs"], np.nan)


def strata_for_half(counts):
    rate = counts["fire"] / counts["size"][:, None]
    cum = np.cumsum(-np.sort(-rate / rate.sum(0), axis=0), axis=0)
    return (cum < K["half"]).sum(0) + 1, rate.argmax(0)


def rounded(values, places=3):
    return [None if np.isnan(v) else round(float(v), places) for v in values]


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    desc    = pd.read_parquet(f"{D}/descriptions.parquet")
    samples = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    cats    = list(strata_of(samples).cat.categories)

    # 1. Counts per stratum on val and test, the dominant stratum and the strata for half of the activations on val
    val  = strata_counts(split="val", desc=desc, samples=samples, cats=cats, suffix=args.suffix)
    test = strata_counts(split="test", desc=desc, samples=samples, cats=cats, suffix=args.suffix)
    k_half, top = strata_for_half(counts=val)
    n_val, skew_val = skew_in(counts=val, top=top)
    n_test, skew_test = skew_in(counts=test, top=top)

    # 2. Eligibility, the two filters and the median of the strata count over the eligible skewed features
    n_fire   = val["fire"].sum(0)
    n_class  = {label: ((val["fire"] - val["ai"]) if label == "human" else val["ai"]).sum(0) for label in ("human", "ai")}
    eligible = (n_fire >= K["min_fire_rate"] * val["n_docs"]) & (n_class["human"] >= K["min_per_class"]) & (n_class["ai"] >= K["min_per_class"])
    skewed   = np.abs(skew_val) >= K["min_skew"]
    median   = float(np.median(k_half[eligible & skewed]))
    concentrated = k_half <= median
    likely = eligible & skewed & concentrated

    # 3. Write the table next to ds_features.json (one entry per described feature, same order)
    out = {
        "stratum": [cats[c] for c in top], "n_val": n_fire.astype(int).tolist(), "n_human": n_class["human"].astype(int).tolist(), "n_ai": n_class["ai"].astype(int).tolist(),
        "skew_val": rounded(skew_val), "k_half": k_half.tolist(), "n_test_in": n_test.astype(int).tolist(), "skew_test": rounded(skew_test),
        "skew_global_val": rounded(skew_global(counts=val)), "skew_global_test": rounded(skew_global(counts=test)),
        "eligible": eligible.astype(int).tolist(), "skewed": skewed.astype(int).tolist(), "concentrated": concentrated.astype(int).tolist(), "likely": likely.astype(int).tolist(),
        "median_k_half": median, "n_val_docs": val["n_docs"], "n_test_docs": test["n_docs"], "filters": K,
    }
    json.dump(out, open(f"{D}/export/ds_filters{args.suffix}.json", "w"), separators=(",", ":"), allow_nan=False)
    print(f"{len(desc)} features, {int(eligible.sum())} eligible, {int((eligible & skewed).sum())} skewed, median strata for half {median}, {int(likely.sum())} likely, {int((eligible & ~likely).sum())} unlikely")


if __name__ == "__main__":
    main()
