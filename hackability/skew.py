"""Concept statistics shared by every concept source (DetectorScope features, shared substrings): the strata, the dispersion of a concept over strata, and the skew inside its dominant stratum and elsewhere.
A concept is described by a boolean (documents x concepts) matrix of where it fires; nothing here depends on how the concept was found."""
import numpy as np
import pandas as pd

from hackability.data import CFG


def strata_of(df):
    return (df.dataset + "/" + df.domain).astype("category")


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
