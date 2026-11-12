"""Our corpus in the dataset layout the DetectorScope library reads (a text column, a model column that is "human" for human text, one parquet file per split), the one piece of glue the library needs.
`ours_ft` (train, validation) feeds its fine-tuning stage, whose validation split picks the checkpoint, so it holds our val documents and never the test documents; `ours` holds all three splits for the later stages.
Every row keeps its row number in samples.parquet (`doc`), the key back to everything else we compute."""
import os

import pandas as pd

from hackability.data import CFG
from hackability.split import load as load_split

W = CFG["work_dir"]
OUT = f"{W}/detectorscope"


def main():
    d = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "label", "generator", "dataset", "domain"])
    d["doc"], d["split"] = range(len(d)), load_split()
    d["model"] = d.generator.where(d.label == 1, "human")
    assert set(d.model[d.label == 0]) == {"human"} and "human" not in set(d.model[d.label == 1])
    for name, splits in (("ours", {"train": 0, "validation": 1, "test": 2}), ("ours_ft", {"train": 0, "validation": 1})):
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        for k, s in splits.items():
            x = d[d.split == s].drop(columns=["split", "generator"])
            if name == "ours_ft" and k == "train":  # a stratified share of train (the library's full fine-tune is about 12 hours on 2 GPUs for all of it); the share is a setting, DS_FT_FRAC
                x = x.groupby(["dataset", "domain", "label"], group_keys=False).sample(frac=float(os.environ.get("DS_FT_FRAC", 0.25)), random_state=CFG["seed"]).sort_values("doc")
            if name == "ours_ft" and k == "validation":
                x = x.sample(CFG["finetune"]["val_docs"], random_state=CFG["seed"]).sort_values("doc")
            x.to_parquet(f"{OUT}/{name}/{k}.parquet", index=False)
            print(name, k, len(x))
    # the documents the SAEs are trained on: a stratified sample of train only, in the save_to_disk layout train_sae reads
    x = d[d.split == 0].groupby(["dataset", "domain", "label"], group_keys=False).sample(frac=float(os.environ.get("DS_SAE_FRAC", 0.25)), random_state=CFG["seed"] + 1).sample(frac=1, random_state=CFG["seed"])
    os.makedirs(f"{OUT}/ours_sae_parquet", exist_ok=True)
    x[["text", "model", "doc"]].to_parquet(f"{OUT}/ours_sae_parquet/train.parquet", index=False)
    print("ours_sae", len(x))
    # val and test samples for the later stages (stratified; every token of every document is stored, so not all of them): a few thousand documents each, DS_EVAL_DOCS
    n = int(os.environ.get("DS_EVAL_DOCS", 20000))
    for k, s_ in (("val", 1), ("test", 2)):
        y = d[d.split == s_]
        y = y.groupby(["dataset", "domain", "label"], group_keys=False).sample(frac=n / len(y), random_state=CFG["seed"] + 2).sample(frac=1, random_state=CFG["seed"])
        os.makedirs(f"{OUT}/ours_{k}_parquet", exist_ok=True)
        y[["text", "model", "doc"]].to_parquet(f"{OUT}/ours_{k}_parquet/train.parquet", index=False)
        print(f"ours_{k}", len(y))


if __name__ == "__main__":
    main()
