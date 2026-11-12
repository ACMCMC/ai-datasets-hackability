"""Our numeric artifact tests (concepts.side / concepts.out_skew and the gates of config.yaml) applied to the DetectorScope features, to see which of them are label-skewed inside one dataset and domain without that skew carrying over to
other datasets: statistics on the val sample, replication on the test sample, with the same thresholds as for the SAE concepts. The judge's template or format verdict is not part of this; the columns line up with ds_features.json (one entry per
described feature, same order) and are written next to it. Needs no GPU and no DetectorScope library: the activation caches are plain npy arrays."""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hackability.concepts import out_skew, side, strata_of
from hackability.data import CFG

W = CFG["work_dir"]
D = f"{W}/detectorscope"
LAYERS, D_SAE = [7, 13, 17, 22], 16384
K = CFG["contamination"]


def fired(split, cols):
    """Boolean [documents, len(cols)] of the features that fire in each document of a split's sample (max activation above zero)."""
    blocks = []
    for L in LAYERS:
        p = f"{D}/act_{split}/mmap/layer{L}"
        crow, col, val, shape = (np.load(f"{p}.{k}.npy") for k in ("crow", "col", "val", "shape"))
        blocks.append(sp.csr_matrix((val, col, crow), shape=tuple(int(v) for v in shape)))
    X = sp.hstack(blocks, format="csc")[:, cols]
    return (X > 0).toarray().astype(np.float32)


def main():
    desc = pd.read_parquet(f"{D}/descriptions.parquet")  # the row order of ds_features.json
    cols = np.array([LAYERS.index(l) * D_SAE + f for l, f in zip(desc.layer, desc.feat)])
    samples = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    cats = list(strata_of(samples).cat.categories)
    stats = {}
    for split in ("val", "test"):
        doc = pd.read_parquet(f"{D}/ours_{split}_parquet/train.parquet", columns=["doc"]).doc.to_numpy()
        s = samples.iloc[doc]
        code = pd.Categorical(strata_of(s).astype(str), categories=cats).codes
        stats[split] = (fired(split, cols), s.label.to_numpy().astype(np.float32), code)
    f, y, code = stats["val"]
    out, *rest = side(f, y, code, len(cats))
    val = out_skew(out, *rest, cats)
    top = val.top_code.to_numpy()
    f, y, code = stats["test"]
    out, *rest = side(f, y, code, len(cats), top=top)
    te = out_skew(out, *rest, cats)
    sk_v, sk_t = (val.ai_frac_top - val.base_top).to_numpy(), (te.ai_frac_top - te.base_top).to_numpy()
    passes = (val.n_in.to_numpy() >= K["min_fire"]) & (np.abs(sk_v) >= K["min_skew"]) & (val.out_skew_lo.to_numpy() <= K["max_out_ratio"] * np.abs(sk_v))
    repl = passes & (te.n_in.to_numpy() > 0) & (np.sign(sk_t) == np.sign(sk_v)) & (np.abs(sk_t) >= K["min_skew"])
    r = lambda v, d=3: [round(float(x), d) for x in v]
    json.dump({"stratum": [cats[c] for c in top], "n_val": val.n_in.astype(int).tolist(), "n_test": te.n_in.astype(int).tolist(), "skew_val": r(sk_v), "skew_test": r(sk_t),
               "out_lo_val": r(val.out_skew_lo), "passes": passes.astype(int).tolist(), "replicates": repl.astype(int).tolist(),
               "gates": {"min_fire": K["min_fire"], "min_skew": K["min_skew"], "max_out_ratio": K["max_out_ratio"]}},
              open(f"{D}/export/ds_artifact.json", "w"), separators=(",", ":"), allow_nan=False)
    print(len(desc), "features;", int(passes.sum()), "pass the numeric tests on val;", int(repl.sum()), "replicate on test")


if __name__ == "__main__":
    main()
