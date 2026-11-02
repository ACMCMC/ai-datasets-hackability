import numpy as np
import pandas as pd

from hackability.data import CFG

W = CFG["work_dir"]
SPLITS = ["train", "val", "test"]


def main():
    """Document-level split stratified by dataset/domain/label. train: SAE and classifiers; val: all curation (concept statistics, judge evidence, thresholds); test: every reported measurement."""
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    key = docs.dataset + "/" + docs.domain + "/" + docs.label.astype(str)
    rng = np.random.default_rng(CFG["seed"])
    split = np.empty(len(docs), dtype=np.int8)
    for _, idx in docs.groupby(key).indices.items():
        idx = rng.permutation(idx)
        a, b = int(round(CFG["split"]["train"] * len(idx))), int(round((CFG["split"]["train"] + CFG["split"]["val"]) * len(idx)))
        split[idx[:a]], split[idx[a:b]], split[idx[b:]] = 0, 1, 2
    pd.DataFrame({"split": split}).to_parquet(f"{W}/splits.parquet")
    print(pd.Series(split).map(dict(enumerate(SPLITS))).value_counts().to_string())


def load():
    return pd.read_parquet(f"{CFG['work_dir']}/splits.parquet").split.to_numpy()


if __name__ == "__main__":
    main()
