"""How many concepts would pass the numeric artifact tests (fires in at least 20 val documents of its dominant stratum, |AI share - base rate| >= 0.25) if the labels carried no information: the labels of val documents are
shuffled inside every stratum and the count is repeated. The out-of-stratum gate is not applied here (it can only remove more), so this is an upper bound of the chance count for gates (a) and (b)."""
import numpy as np
import pandas as pd
import torch

from hackability.concepts import strata_of
from hackability.data import CFG
from hackability.split import load as load_split

W = CFG["work_dir"]


def main():
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st, sp, y = strata_of(docs).astype(str).to_numpy(), load_split(), docs.label.to_numpy()
    cs = pd.read_parquet(f"{W}/concept_stats.parquet")
    pooled = torch.load(f"{W}/activations.pt", weights_only=False)["pooled"]
    rng = np.random.default_rng(0)
    real, null = 0, []
    for rep in range(6):
        cnt = 0
        for s, g in cs.groupby("top_stratum"):
            m = np.flatnonzero((st == s) & (sp == 1))
            F = (pooled[torch.from_numpy(m)][:, torch.from_numpy(g.index.to_numpy())] > 0).float().numpy()
            yy = y[m].astype(np.float32) if rep == 0 else rng.permutation(y[m]).astype(np.float32)
            n = F.sum(0)
            ai = (F.T @ yy) / np.maximum(n, 1)
            ok = (n >= 20) & (np.abs(ai - yy.mean()) >= 0.25)
            cnt += int(ok.sum())
        if rep == 0:
            real = cnt
        else:
            null.append(cnt)
    print("concepts passing gates (a) and (b): real labels", real, "; shuffled labels", null, "mean", np.mean(null))
    pd.DataFrame({"run": ["real labels"] + [f"shuffled {i + 1}" for i in range(len(null))], "concepts_passing": [real] + null}).to_csv(f"{W}/concept_null.csv", index=False)


if __name__ == "__main__":
    main()
