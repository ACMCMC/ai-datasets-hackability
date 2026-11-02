"""Share of test documents (per dataset and class) with at least one artifact concept of their stratum, for artifact sets of increasing permissiveness: the first set; plus the second look's strict admission; plus a looser one
(both passes name an artifact, fidelity >= 0.7, quotes not required); plus every concept both passes call an artifact. Documents only count concepts of their own stratum, as in contaminated_share.py."""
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
    first = pd.read_parquet(f"{W}/autointerp_first.parquet")
    o = pd.read_parquet(f"{W}/rejudge_flags.parquet")
    dropped = o[o.group == "dropped"]
    base = set(pd.read_parquet(f"{W}/artifacts_A_first.parquet").index)
    sets = {"first set": base,
            "+ strict second look": base | set(dropped.index[dropped.admit]),
            "+ looser (fidelity >= 0.7)": base | set(dropped.index[dropped.both & (dropped.fidelity >= 0.7)]),
            "+ every both-pass concept": base | set(dropped.index[dropped.both])}
    pooled = torch.load(f"{W}/activations.pt", weights_only=False)["pooled"]
    top = first.top_stratum
    rows = []
    for name, ids in sets.items():
        ids = np.array(sorted(ids))
        for s in sorted(set(st)):
            cs = ids[(top.reindex(ids) == s).to_numpy()]
            if len(cs) == 0:
                continue
            fired = (pooled[:, torch.from_numpy(cs)] > 0).any(1).numpy()
            for lab, nm in ((0, "human"), (1, "AI")):
                m = (st == s) & (sp == 2) & (y == lab)
                rows.append({"set": name, "dataset": s.split("/")[0], "class": nm, "n": int(m.sum()), "hit": int((fired & m).sum())})
    t = pd.DataFrame(rows)
    tot = pd.concat([pd.DataFrame([{"set": n, "dataset": d, "class": c, "n": int(((st == s) & (sp == 2) & (y == l)).sum()) } for s in sorted(set(st)) for d in [s.split("/")[0]] for c, l in (("human", 0), ("AI", 1))]) for n in sets])
    full = tot.groupby(["set", "dataset", "class"]).n.sum().rename("n_all").reset_index().drop_duplicates()
    g = t.groupby(["set", "dataset", "class"]).hit.sum().reset_index().merge(full, on=["set", "dataset", "class"], how="right").fillna({"hit": 0})
    g["share"] = g.hit / g.n_all
    p = g.pivot_table(index="dataset", columns=["class", "set"], values="share").round(3)
    p.to_csv(f"{W}/sensitivity_sets.csv")
    pd.set_option("display.width", 250)
    print(p.to_string())
    print({k: len(v) for k, v in sets.items()})


if __name__ == "__main__":
    main()
