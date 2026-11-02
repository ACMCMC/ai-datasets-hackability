import os

import numpy as np
import pandas as pd
import torch
from sae_lens import SAE

from hackability.concepts import strata_of
from hackability.contamination import candidates
from hackability.data import CFG, SUF, TAG
from hackability.split import load as load_split
from hackability.sae import DEV, load_cells

W, C = CFG["work_dir"], CFG["cleaning"]
SPL = int(os.environ.get("CLEAN_SPLIT", 2))  # 2 = test (the interventions); 0 / 1 = train / val documents, used to train detectors on cleaned data


@torch.no_grad()
def cell_hits(cand, doc_stratum, categories, x, meta, own=True):
    """Boolean per cell: does any artifact concept fire (own: only those of the cell's own stratum; otherwise any artifact concept)."""
    z = torch.load(f"{W}/sae/zscore.pt")
    mu, sd = z["mu"].to(DEV), z["sd"].to(DEV)
    sae = SAE.load_from_disk(f"{W}/sae", device=str(DEV)).eval()
    ids = torch.tensor(cand.index.to_numpy(), device=DEV)
    owner = torch.tensor(pd.Categorical(cand.top_stratum, categories=categories).codes, device=DEV).long()
    cell_stratum = torch.from_numpy(doc_stratum[meta.doc.to_numpy()]).to(DEV).long()
    hit = torch.zeros(len(x), dtype=torch.bool, device=DEV)
    for s in range(0, len(x), 32768):
        a = sae.encode((x[s:s + 32768].to(DEV).float() - mu) / sd)[:, ids] > 0
        hit[s:s + 32768] = (a & (owner[None] == cell_stratum[s:s + 32768, None])).any(1) if own else a.any(1)
    return hit.cpu().numpy()


def delete(text, spans):
    """Replace each (merged) char span by one space, same procedure for artifact and random control."""
    out, last = [], 0
    for a, b in sorted(spans):
        if a < last:
            a = last
        if b <= a:
            continue
        out.append(text[last:a])
        out.append(" ")
        last = b
    out.append(text[last:])
    return "".join(out)


def main():
    main = pd.read_parquet(f"{W}/samples.parquet")
    cand, _ = candidates(main, strata_of(main), pd.read_parquet(f"{W}/concept_stats.parquet"))  # artifacts are always curated on the main corpus (val documents)
    docs = pd.read_parquet(f"{W}/samples{SUF}.parquet")
    st = strata_of(docs)
    x, meta = load_cells(f"{TAG}_cells" if TAG else "cells")
    if not TAG:  # artifacts are curated on val; the interventions run on test documents only
        sel = load_split()[meta.doc.to_numpy()] == SPL
        x, meta = x[torch.from_numpy(sel)], meta[sel].reset_index(drop=True)
    meta["hit"] = cell_hits(cand, st.cat.codes.to_numpy(), st.cat.categories, x, meta)
    meta = meta.sort_values(["doc", "c0"]).reset_index(drop=True)
    rng = np.random.default_rng(CFG["seed"])
    pad = C["pad_cells"]
    rows = []
    for doc, g in meta.groupby("doc"):
        if not g.hit.any():
            continue
        c0, c1, hit = g.c0.to_numpy(), g.c1.to_numpy(), g.hit.to_numpy()
        n = len(g)
        mark = np.zeros(n, bool)
        for i in np.flatnonzero(hit):
            mark[max(0, i - pad):i + pad + 1] = True
        k = int(mark.sum())
        # random control: as many 16-token cells as the artifact deletion removed (hit cells and their neighbors), chosen uniformly at random among the non-artifact cells and independently,
        # so they can land anywhere, adjacent or not
        t = docs.text.iat[doc]
        free = np.flatnonzero(~mark)
        rnd = rng.choice(free, size=min(k, len(free)), replace=False) if len(free) else np.array([], int)
        rows.append({"doc": doc, "n_cells": n, "n_removed": k, "n_removed_random": len(rnd),
                     "text_clean": delete(t, list(zip(c0[mark], c1[mark]))), "text_random": delete(t, list(zip(c0[rnd], c1[rnd])))})
    out = docs.assign(doc=np.arange(len(docs)), stratum=st.astype(str)).merge(pd.DataFrame(rows), on="doc", how="left")
    out["hit"] = out.text_clean.notna()
    out["text_clean"] = out.text_clean.fillna(out.text)
    out["text_random"] = out.text_random.fillna(out.text)
    keep = (out.stratum.isin(cand.top_stratum.unique()) if SPL == 2 else True) & ((load_split() == SPL) if not TAG else True)
    out[keep].reset_index(drop=True).to_parquet(f"{W}/eval_sets{SUF}{f'_split{SPL}' if SPL != 2 else ''}.parquet")
    print(out[keep].groupby("stratum").agg(n=("doc", "size"), hit=("hit", "mean"), removed=("n_removed", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
