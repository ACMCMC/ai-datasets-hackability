import os

import numpy as np
import pandas as pd
import torch
from sae_lens import SAE

from hackability.data import CFG
from hackability.sae import DEV, load_cells
from hackability.split import load as load_split

K = CFG["evidence"]["per_group"]
B = 32768


def strata_of(df):
    return (df.dataset + "/" + df.domain).astype("category")


def load_sae():
    z = torch.load(f"{CFG['work_dir']}/sae/zscore.pt")
    sae = SAE.load_from_disk(f"{CFG['work_dir']}/sae", device=str(DEV)).eval()
    return sae, z["mu"].to(DEV), z["sd"].to(DEV)


@torch.no_grad()
def encode_pooled():
    """Doc-level max-pooled concept activations for every document (train, val and test)."""
    torch.cuda.set_per_process_memory_fraction(0.90, DEV)
    x, meta = load_cells()
    sae, mu, sd = load_sae()
    n_docs, m = int(meta.doc.max()) + 1, sae.cfg.d_sae
    pooled = torch.zeros(n_docs, m, dtype=torch.float16, device=DEV)
    docs = torch.from_numpy(meta.doc.to_numpy()).to(DEV)
    for s in range(0, len(x), B):
        a = sae.encode((x[s:s + B].to(DEV).float() - mu) / sd)
        pooled.index_reduce_(0, docs[s:s + B], a.half(), "amax")
    torch.save({"pooled": pooled.cpu(), "meta": meta}, f"{CFG['work_dir']}/activations.pt")


@torch.no_grad()
def encode_evidence(top, code, y, sp):
    """For every concept, the top-K cells of its dominant stratum (top: stratum code per concept), kept separately for val/test documents and each label."""
    x, meta = load_cells()
    sae, mu, sd = load_sae()
    m, S = sae.cfg.d_sae, int(code.max()) + 1
    tp, dcode, dy, dsp = (torch.as_tensor(v, device=DEV).long() for v in (top, code, y, sp))
    cs = [torch.where(tp == s)[0] for s in range(S)]
    V = torch.full((m, 2, 2, K), -1.0, device=DEV)
    I = torch.zeros((m, 2, 2, K), dtype=torch.long, device=DEV)
    docs = torch.from_numpy(meta.doc.to_numpy()).to(DEV)
    for s0 in range(0, len(x), B):
        a = sae.encode((x[s0:s0 + B].to(DEV).float() - mu) / sd)
        d = docs[s0:s0 + B]
        cc, cl, cp = dcode[d], dy[d], dsp[d]
        for s in range(S):
            if not len(cs[s]):
                continue
            for p in (0, 1):
                for l in (0, 1):
                    rows = torch.where((cc == s) & (cp == p + 1) & (cl == l))[0]
                    if not len(rows):
                        continue
                    v, i = a[rows][:, cs[s]].topk(min(K, len(rows)), dim=0)
                    cv, ci = torch.cat([V[cs[s], p, l], v.T], 1), torch.cat([I[cs[s], p, l], (rows[i] + s0).T], 1)
                    nv, j = cv.topk(K, 1)
                    V[cs[s], p, l], I[cs[s], p, l] = nv, ci.gather(1, j)
    torch.save({"V": V.cpu(), "I": I.cpu(), "meta": meta}, f"{CFG['work_dir']}/evidence.pt")


def dispersion(fire, size, tau):
    """Normalized entropy of a concept's size-adjusted firing share over strata; tau pseudo-firings spread
    uniformly pull low-support concepts toward 'dispersed' without a hard support gate."""
    adj = fire * (size.mean() / size)[:, None]
    q = (adj + tau / len(size)) / (adj.sum(0) + tau)
    h = -(q * np.log(q)).sum(0)
    return pd.DataFrame({"entropy": h / np.log(len(size)), "eff_strata": np.exp(h), "top_share": q.max(0),
                         "top_code": q.argmax(0), "n_fire": fire.sum(0), "fire_rate": fire.sum(0) / size.sum()})


def side(fired, y, code, n_strata, top=None):
    """Concept statistics over one set of documents. top: dominant stratum per concept; taken from the dispersion when None."""
    onehot = np.zeros((len(code), n_strata), dtype=np.float32)
    onehot[np.arange(len(code)), code] = 1
    fire, size = onehot.T @ fired, onehot.sum(0)
    ai = onehot.T @ (fired * y[:, None])
    base = (onehot.T @ y) / size
    out = dispersion(fire, size, CFG["dispersion"]["pseudo_count"])
    if top is not None:
        out["top_code"] = top
    top = out.top_code.to_numpy()
    cols = np.arange(len(top))
    out["n_in"] = fire[top, cols]
    out["ai_frac_top"] = ai[top, cols] / np.maximum(fire[top, cols], 1)
    out["base_top"] = base[top]
    # does the dominant-stratum skew carry over to strata that share neither its domain nor its dataset? mean (label - stratum base rate) over the
    # firing docs there, signed like the dominant-stratum skew; out_skew_lo is a one-sided 95% lower bound (label sd <= 0.5)
    return out, fire, ai, base, top, cols


def out_skew(out, fire, ai, base, top, cols, cats):
    fam = {s: f for f, ss in CFG["domain_family"].items() for s in ss}
    famcode = pd.Series([fam.get(n, n) for n in cats]).astype("category").cat.codes.to_numpy()
    dset = pd.Series([n.split("/")[0] for n in cats]).astype("category").cat.codes.to_numpy()
    other = (famcode[:, None] != famcode[top][None, :]) & (dset[:, None] != dset[top][None, :])
    n_out = (fire * other).sum(0)
    out_sum = ((ai - base[:, None] * fire) * other).sum(0)
    sign = np.sign(out["ai_frac_top"] - base[top])
    out["n_out"] = n_out
    out["out_skew"] = np.where(n_out > 0, sign * out_sum / np.maximum(n_out, 1), 0.0)
    out["out_skew_lo"] = out.out_skew - 1.645 * 0.5 / np.sqrt(np.maximum(n_out, 1))
    return out


def main():
    W = CFG["work_dir"]
    if not os.path.exists(f"{W}/activations.pt"):
        encode_pooled()
    a = torch.load(f"{W}/activations.pt", weights_only=False)
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st = strata_of(docs)
    cats, code, y, sp = list(st.cat.categories), st.cat.codes.to_numpy(), docs.label.to_numpy().astype(np.float32), load_split()
    fired = (a["pooled"] > 0).numpy().astype(np.float32)
    parts = {}
    for name, k in (("val", 1), ("test", 2)):
        msk = sp == k
        parts[name] = (msk, fired[msk], y[msk], code[msk])
    val = side(parts["val"][1], parts["val"][2], parts["val"][3], len(cats))
    stats = out_skew(val[0], *val[1:], cats)
    te = side(parts["test"][1], parts["test"][2], parts["test"][3], len(cats), top=stats.top_code.to_numpy())
    te_out = out_skew(te[0], *te[1:], cats)
    for c in ("n_in", "ai_frac_top", "base_top", "n_out", "out_skew", "out_skew_lo"):
        stats[c + "_te"] = te_out[c].to_numpy()
    stats["top_stratum"] = stats.top_code.map(dict(enumerate(cats)))
    stats.index.name = "concept"
    stats.sort_values("entropy").to_parquet(f"{W}/concept_stats.parquet")
    print(stats.sort_values("entropy").head(10).to_string())
    if not os.path.exists(f"{W}/evidence.pt") or os.environ.get("REDO_EVIDENCE"):
        encode_evidence(stats.sort_index().top_code.to_numpy(), code, y, sp)


if __name__ == "__main__":
    main()
