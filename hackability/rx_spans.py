import pandas as pd
import torch
from sae_lens import SAE

from hackability.concepts import strata_of
from hackability.data import CFG
from hackability.sae import DEV, load_cells
from hackability.split import load as load_split

W = CFG["work_dir"]
CH = int(__import__("os").environ.get("RX_CHUNK", 32768))


@torch.no_grad()
def main():
    """Cells in which each canonical artifact cluster fires (any member concept, own stratum only), for all train/val/test documents: the ground truth the regexes are written for and checked against."""
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st = strata_of(docs)
    code = st.cat.codes.to_numpy()
    cl = pd.read_parquet(f"{W}/artifact_clusters.parquet")
    a = pd.read_parquet(f"{W}/artifacts_A_clustered.parquet")
    x, meta = load_cells("cells")
    z = torch.load(f"{W}/sae/zscore.pt")
    mu, sd = z["mu"].to(DEV), z["sd"].to(DEV)
    sae = SAE.load_from_disk(f"{W}/sae", device=str(DEV)).eval()
    ids = torch.tensor(a.index.to_numpy(), device=DEV)
    owner = torch.tensor(a.cluster_canonical.to_numpy(), device=DEV).long()
    cat = torch.tensor(pd.Categorical(a.top_stratum, categories=st.cat.categories).codes, device=DEV).long()
    ncl = int(cl.index.max()) + 1
    M = torch.zeros(len(a), ncl, device=DEV)
    M[torch.arange(len(a), device=DEV), owner] = 1
    cl_cat = torch.full((ncl,), -1, device=DEV).long()
    for c, s in cl.stratum.items():
        cl_cat[c] = list(st.cat.categories).index(s)
    cell_s = torch.from_numpy(code[meta.doc.to_numpy()]).to(DEV).long()
    rows = []
    for s in range(0, len(x), CH):
        act = (sae.encode((x[s:s + CH].to(DEV).float() - mu) / sd)[:, ids] > 0).float()
        hit = (act @ M > 0) & (cl_cat[None] == cell_s[s:s + CH, None])
        r, c = hit.nonzero(as_tuple=True)
        rows.append(pd.DataFrame({"cell": (r + s).cpu().numpy(), "cluster": c.cpu().numpy()}))
    h = pd.concat(rows, ignore_index=True)
    m = meta.iloc[h.cell.to_numpy()].reset_index(drop=True)
    h = pd.DataFrame({"cluster": h.cluster.to_numpy(), "doc": m.doc.to_numpy(), "c0": m.c0.to_numpy(), "c1": m.c1.to_numpy()})
    h["split"] = load_split()[h.doc.to_numpy()]
    h.to_parquet(f"{W}/rx_hits.parquet")
    print(len(h), "hit cells;", h.groupby("split").size().to_dict(), "; clusters with hits", h.cluster.nunique(), "of", len(cl))


if __name__ == "__main__":
    main()
