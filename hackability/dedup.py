"""Deduplication of the two concept sources. A DetectorScope feature and a shared substring that fire on the same documents of the same stratum are one finding. Their firing is compared on the stratum's val and test sample documents (the only documents
with DetectorScope activations) by the correlation of the two firing indicators after removing each class's own rate (a partial correlation given the label), so that two concepts that merely both mark the AI documents are not taken for one;
pairs with at least MIN_SHARED shared documents and a correlation of at least CORR are linked, and the clusters (groups of one source) they connect become one canonical artifact. CORR was chosen from the sweep (`sweep`, written to the report): below it the
number of merges keeps growing and pairs of frequent concepts that only co-occur appear, above it templates that fire on the same documents are left apart."""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CORR, MIN_SHARED = 0.7, 5


def pair_stats(F, sample, code, y, cand, g, gtop, S):
    """Counts per class of the firing of every candidate feature (cand[s]: feature columns of stratum s) and substring group (rows of g) of a stratum on that stratum's val and test sample documents.
    One row per pair with at least one shared document."""
    rows = []
    for s in range(S):
        fe, sb = np.asarray(cand.get(s, []), int), np.flatnonzero(gtop == s)
        if not len(fe) or not len(sb):
            continue
        pv, pt = np.flatnonzero(code[sample["val"]] == s), np.flatnonzero(code[sample["test"]] == s)
        pool = np.concatenate([sample["val"][pv], sample["test"][pt]])
        A = np.concatenate([F["val"][pv][:, fe], F["test"][pt][:, fe]]) > 0
        B = np.stack([np.isin(pool, np.array(g.rep_docs.iat[k])) for k in sb], 1)
        lab = y[pool]
        cnt = {}
        for c, m in ((0, lab == 0), (1, lab == 1)):
            a, b = A[m].astype(np.float32), B[m].astype(np.float32)
            cnt[c] = (a.T @ b, a.sum(0), b.sum(0), int(m.sum()))
        tot = cnt[0][0] + cnt[1][0]
        for i, k in zip(*np.nonzero(tot)):
            rows.append((s, int(fe[i]), int(sb[k]), int(cnt[0][1][i] + cnt[1][1][i]), int(cnt[0][2][k] + cnt[1][2][k]), int(tot[i, k]), int(cnt[0][0][i, k]), int(cnt[0][1][i]), int(cnt[0][2][k]), cnt[0][3],
                         int(cnt[1][0][i, k]), int(cnt[1][1][i]), int(cnt[1][2][k]), cnt[1][3]))
    P = pd.DataFrame(rows, columns=["s", "f", "g", "nA", "nB", "shared", "sh_h", "a_h", "b_h", "n_h", "sh_ai", "a_ai", "b_ai", "n_ai"])
    num = vara = varb = 0
    for c in ("h", "ai"):
        sh, a, b, n = P[f"sh_{c}"], P[f"a_{c}"], P[f"b_{c}"], P[f"n_{c}"].replace(0, 1)
        num, vara, varb = num + (sh - a * b / n), vara + (a - a * a / n), varb + (b - b * b / n)
    P["r_class"] = num / np.sqrt(np.maximum(vara * varb, 1e-9))
    N = P.n_h + P.n_ai
    P["r_pooled"] = (N * P.shared - P.nA * P.nB) / np.sqrt(np.maximum(P.nA * (N - P.nA) * P.nB * (N - P.nB), 1e-9))
    return P


def edges(P):
    return P[(P.shared >= MIN_SHARED) & (P.r_class >= CORR)]


def sweep(P, n_feat, n_group):
    """For every threshold and for the pooled and the class-adjusted correlation: the linked pairs, the substring groups and features involved, the merged findings, and the size of the largest one."""
    out = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        for name, col in (("pooled", "r_pooled"), ("class-adjusted", "r_class")):
            e = P[(P.shared >= MIN_SHARED) & (P[col] >= t)]
            if not len(e):
                out.append((t, name, 0, 0, 0, 0, 0))
                continue
            A = coo_matrix((np.ones(len(e)), (e.f.to_numpy(), n_feat + e.g.to_numpy())), shape=(n_feat + n_group,) * 2)
            _, lab = connected_components(A, directed=False)
            sizes = np.bincount(lab[np.unique(np.concatenate([e.f.to_numpy(), n_feat + e.g.to_numpy()]))])
            sizes = sizes[sizes > 0]
            out.append((t, name, len(e), int(e.g.nunique()), int(e.f.nunique()), len(sizes), int(sizes.max())))
    return pd.DataFrame(out, columns=["threshold", "correlation", "linked pairs", "substring groups", "features", "findings", "largest finding"])
