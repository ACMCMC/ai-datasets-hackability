"""Concept detection by shared substrings, with no n-gram size to choose. Within a dataset/domain stratum, every maximal repeated substring (it cannot be extended left or right without losing occurrences) found in enough train
documents is a candidate, whatever its length: a suffix array and its LCP array give all of them at once, and the number of distinct AI and human documents each occurs in is counted exactly (offline, with a Fenwick tree).
Candidates are then measured like every other concept (hackability.concepts.side and out_skew): skew inside the stratum on val, no carry-over to unrelated strata, replication on test.
  discover(texts, groups, n_groups, min_docs) -> candidates of one stratum: string and the documents it occurs in per group (split and class)
  close(cands)                       -> drops a string contained in a longer one that occurs in the same documents
  main()                             -> every stratum: candidates found with train, val and test documents in one suffix array and measured per split, gates of config.yaml, groups of candidates that fire on the same documents; written to substr_candidates.parquet"""
import os
import sys
import warnings

import numba
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from hackability.concepts import out_skew, side, strata_of
from hackability.data import CFG
from hackability.split import load as load_split
import numpy as np
from pydivsufsort import divsufsort, kasai


@numba.njit(cache=True)
def lcp_intervals(lcp):
    """The lcp-intervals (h, l, r) of a suffix array: the groups of suffixes sharing a prefix of length h that cannot be extended (right-maximal repeats)."""
    n = len(lcp)
    H, L, R = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32)
    sh, sl = np.empty(n + 1, np.int32), np.empty(n + 1, np.int32)
    k, top = 0, 1
    sh[0], sl[0] = 0, 0
    for i in range(1, n + 1):
        cur = lcp[i] if i < n else -1
        lb = i - 1
        while top > 0 and cur < sh[top - 1]:
            top -= 1
            H[k], L[k], R[k] = sh[top], sl[top], i - 1
            k += 1
            lb = sl[top]
        if i < n and (top == 0 or cur > sh[top - 1]):
            sh[top], sl[top] = cur, lb
            top += 1
    return H[:k], L[:k], R[:k]


@numba.njit(cache=True)
def distinct_docs(doc_at, ok, L, R, n_docs):
    """For every query range [L, R] of the suffix array, the number of distinct documents among the suffixes with ok set (a position counts when the previous suffix of its document lies before L)."""
    n = len(doc_at)
    last = np.full(n_docs, -1, np.int64)
    prev = np.full(n, -1, np.int64)
    for i in range(n):
        d = doc_at[i]
        if d >= 0 and ok[i]:
            prev[i] = last[d]
            last[d] = i
    pos = np.flatnonzero(ok & (doc_at >= 0))
    order_p = pos[np.argsort(prev[pos], kind="mergesort")]
    order_q = np.argsort(L, kind="mergesort")
    bit = np.zeros(n + 1, np.int64)
    out = np.zeros(len(L), np.int64)
    ptr = 0
    for qi in order_q:
        lq = L[qi]
        while ptr < len(order_p) and prev[order_p[ptr]] < lq:
            j = order_p[ptr] + 1
            while j <= n:
                bit[j] += 1
                j += j & -j
            ptr += 1
        s = 0
        j = R[qi] + 1
        while j > 0:
            s += bit[j]
            j -= j & -j
        j = L[qi]
        while j > 0:
            s -= bit[j]
            j -= j & -j
        out[qi] = s
    return out


@numba.njit(cache=True)
def sa_range(data, sa, pat):
    """The range [lo, hi) of the suffix array whose suffixes start with pat (binary search)."""
    n, m = len(sa), len(pat)
    lo, hi = 0, n
    while lo < hi:  # first suffix >= pat
        mid = (lo + hi) // 2
        p, c = sa[mid], 0
        while c < m and p + c < len(data) and data[p + c] == pat[c]:
            c += 1
        less = (c < m) and (p + c >= len(data) or data[p + c] < pat[c])
        if less:
            lo = mid + 1
        else:
            hi = mid
    first = lo
    hi = n
    while lo < hi:  # first suffix that does not start with pat
        mid = (lo + hi) // 2
        p, c = sa[mid], 0
        while c < m and p + c < len(data) and data[p + c] == pat[c]:
            c += 1
        if c == m:
            lo = mid + 1
        else:
            hi = mid
    return first, lo


def build_index(texts, path):
    """One suffix array over all the given documents (val and test of every stratum), saved to path, to ask which documents contain a string."""
    parts = [t.replace("\x00", " ").encode("utf-8") for t in texts]
    data = np.array(bytearray(b"\x00".join(parts)), dtype=np.uint8)
    starts = np.cumsum([0] + [len(p) + 1 for p in parts[:-1]]).astype(np.int64)
    np.save(f"{path}_data.npy", data)
    np.save(f"{path}_sa.npy", divsufsort(data))
    np.save(f"{path}_starts.npy", starts)


class Index:
    def __init__(self, path):
        self.data, self.sa, self.starts = (np.load(f"{path}_{k}.npy", mmap_mode="r") for k in ("data", "sa", "starts"))

    def docs(self, string):
        """Sorted indices of the indexed documents that contain string."""
        lo, hi = sa_range(self.data, self.sa, np.frombuffer(string.encode("utf-8"), dtype=np.uint8))
        return np.unique(np.searchsorted(self.starts, np.asarray(self.sa[lo:hi]), side="right") - 1)


def discover(texts, groups, n_groups, min_docs=15, min_group_docs=0):
    """Maximal repeated substrings of a set of documents that occur in at least min_docs of them. groups gives every document a group in [0, n_groups) (here split and class together); the result is a list of
    (string, counts) with counts[g] the number of distinct documents of group g the string occurs in. Strings are cut at document ends."""
    groups = np.asarray(groups)
    parts = [t.replace("\x00", " ").encode("utf-8") for t in texts]
    data = np.array(bytearray(b"\x00".join(parts)), dtype=np.uint8)
    doc = np.full(len(data), -1, np.int32)
    start = 0
    for d, p in enumerate(parts):
        doc[start:start + len(p)] = d
        start += len(p) + 1
    sa = divsufsort(data)
    lcp = np.concatenate([[0], kasai(data, sa)[:-1]]).astype(np.int32)  # lcp[i] = longest common prefix of the suffixes sa[i - 1] and sa[i] (kasai returns it for sa[i] and sa[i + 1])
    H, L, R = lcp_intervals(lcp)
    doc_at = doc[sa]
    grp_at = np.where(doc_at >= 0, groups[np.maximum(doc_at, 0)], -1)
    counts = np.stack([distinct_docs(doc_at, grp_at == g, L, R, len(parts)) for g in range(n_groups)], 1)
    pb = np.where(sa > 0, data[np.maximum(sa - 1, 0)].astype(np.int16), -1)  # the byte before each suffix: an interval is left-maximal when these differ
    ch = np.concatenate([[0], np.cumsum(pb[1:] != pb[:-1])])
    left_max = ch[R] - ch[L] > 0
    zero = np.flatnonzero(data == 0)
    j = np.searchsorted(zero, sa[L])
    nxt = np.where(j < len(zero), zero[np.minimum(j, len(zero) - 1)], len(data))  # the end of the document the representative suffix is in
    eff = np.minimum(H, nxt - sa[L])
    good = (counts.sum(1) >= min_docs) & left_max & (eff >= 1) & (H > 0)
    out = {}
    # an interval whose common prefix lies inside one document is exact; one that also contains the document-ending separator (H = eff + 1) describes the string cut at the document end only when no interval
    # inside the document covers it (all its occurrences then end a document); anything longer is a narrower set of occurrences and is skipped
    for primary in (True, False):
        for i in np.flatnonzero(good & ((H <= eff) if primary else (H == eff + 1))):
            raw = bytes(data[sa[L[i]]:sa[L[i]] + eff[i]])
            s = raw.decode("utf-8", "ignore")
            if s and s.encode("utf-8") == raw and s not in out:  # a cut through a multi-byte character is not a string of the text
                out[s] = tuple(int(v) for v in counts[i])
    return list(out.items())


W, K = CFG["work_dir"], CFG["contamination"]
MIN_DOCS, TRAIN_SKEW = 15, 0.2  # train documents a candidate occurs in, and the train skew that gets it measured on val (looser than the val gate)


def close(cands):
    """A string contained in a longer candidate with the same document counts occurs in exactly the same documents: keep the longer one. cands: list of (string, counts)."""
    kept, by = [], {}
    for c in sorted(cands, key=lambda c: -len(c[0])):
        if any(c[0] in k for k in by.get(c[1], ())):
            continue
        by.setdefault(c[1], []).append(c[0])
        kept.append(c)
    return kept


def fire(strings, texts):
    """Boolean [len(texts), len(strings)]: does each text contain each string."""
    return np.array([[s in t for s in strings] for t in texts], dtype=bool).reshape(len(texts), len(strings))


def stratum(name, mine, cats, rows, path):
    """Candidates of one stratum with their statistics, saved to substr_parts/. mine: this stratum's documents (text, label, split); rows: label, code and split of the indexed documents (val and test of every stratum); path: the index.
    The stratum's train, val and test documents go into one suffix array, so the exact number of documents of each split and class a string occurs in comes with the discovery; only the survivors of the in-stratum gates are
    matched against the other strata, through the index."""
    top = cats.index(name)
    part = f"{W}/substr_parts/{top}"
    if os.path.exists(f"{part}.parquet"):
        return top
    print("stratum", name, len(mine), "documents", int(mine.text.str.len().sum()), "characters", flush=True)
    g = (mine.split * 2 + mine.label).to_numpy()  # group = split * 2 + class
    base = {s: mine[mine.split == s].label.mean() for s in (0, 1, 2)}
    cand = discover(mine.text.tolist(), g, 6, MIN_DOCS)
    keep = []
    for s, c in cand:
        n_tr, n_va = c[0] + c[1], c[2] + c[3]
        if n_tr >= MIN_DOCS and abs(c[1] / n_tr - base[0]) >= TRAIN_SKEW and n_va >= K["min_fire"] and abs(c[3] / n_va - base[1]) >= K["min_skew"]:
            keep.append((s, c))
    keep = close(keep)
    if not keep:
        pd.DataFrame().to_parquet(f"{part}.parquet")
        return top
    strings = [s for s, _ in keep]
    c = np.array([c for _, c in keep])
    idx = Index(path)
    code, label, split = rows.code.to_numpy(), rows.label.to_numpy().astype(np.float32), rows.split.to_numpy()
    S = len(cats)
    fire_v, ai_v, fire_t, ai_t = (np.zeros((S, len(strings)), np.float32) for _ in range(4))
    for j, st in enumerate(strings):
        d = idx.docs(st)
        for fire_a, ai_a, sp in ((fire_v, ai_v, 1), (fire_t, ai_t, 2)):
            m = split[d] == sp
            fire_a[:, j] = np.bincount(code[d][m], minlength=S)
            ai_a[:, j] = np.bincount(code[d][m], weights=label[d][m], minlength=S)
    vm = split == 1
    base_all = np.bincount(code[vm], weights=label[vm], minlength=S) / np.maximum(np.bincount(code[vm], minlength=S), 1)
    top_a = np.full(len(strings), top)
    cols = np.arange(len(strings))
    o = pd.DataFrame({"n_in": fire_v[top], "ai_frac_top": ai_v[top] / np.maximum(fire_v[top], 1), "base_top": base_all[top]})
    vs = out_skew(o, fire_v, ai_v, base_all, top_a, cols, cats)
    n_v, n_t = c[:, 2] + c[:, 3], c[:, 4] + c[:, 5]
    sk_v = c[:, 3] / np.maximum(n_v, 1) - base[1]
    sk_t = c[:, 5] / np.maximum(n_t, 1) - base[2]
    passes = (n_v >= K["min_fire"]) & (np.abs(sk_v) >= K["min_skew"]) & (vs.out_skew_lo.to_numpy() <= K["max_out_ratio"] * np.abs(sk_v))
    repl = passes & (n_t > 0) & (np.sign(sk_t) == np.sign(sk_v)) & (np.abs(sk_t) >= K["min_skew"])
    df = pd.DataFrame({"stratum": name, "string": strings, "n_train": c[:, 0] + c[:, 1], "n_val": n_v, "skew_val": sk_v, "n_out": vs.n_out.to_numpy().astype(int), "out_skew": vs.out_skew.to_numpy(),
                       "out_skew_lo": vs.out_skew_lo.to_numpy(), "n_test": n_t, "skew_test": sk_t, "passes": passes, "replicates": repl})
    df["cluster"] = -1
    ix = np.flatnonzero(passes)
    if len(ix) > 1:  # candidates that fire on (nearly) the same val documents of the stratum are one finding
        inn = mine[mine.split == 1]
        sel = fire([strings[i] for i in ix], inn.text.tolist()).astype(np.float32)
        n = sel.sum(0)
        D = 1 - (sel.T @ sel) / np.maximum(np.minimum(n[:, None], n[None, :]), 1)
        np.fill_diagonal(D, 0)
        df.loc[df.index[ix], "cluster"] = fcluster(linkage(squareform(np.clip(D, 0, None), checks=False), "average"), 0.5, "distance")
    elif len(ix) == 1:
        df.loc[df.index[ix], "cluster"] = 1
    np.savez_compressed(f"{part}.npz", fire_val=fire_v.T.astype(np.int32), ai_val=ai_v.T.astype(np.int32), fire_test=fire_t.T.astype(np.int32), ai_test=ai_t.T.astype(np.int32))
    df.to_parquet(f"{part}.parquet")
    return top


def main(only=None):
    warnings.filterwarnings("ignore")
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "label", "dataset", "domain"])
    st = strata_of(docs)
    docs["stratum"], docs["code"], docs["split"] = st.astype(str), st.cat.codes.to_numpy(), load_split()
    cats = list(st.cat.categories)
    names = [n for n in cats if not only or n in only]
    rows = docs[docs.split > 0][["label", "code", "split"]].reset_index(drop=True)
    path = f"{W}/substr_index"
    if not os.path.exists(f"{path}_sa.npy"):
        build_index(docs.text[docs.split > 0].tolist(), path)
    os.makedirs(f"{W}/substr_parts", exist_ok=True)
    discover(["abcab", "abcabd", "xabc"], [0, 1, 2], 3, 2)  # compile the numba functions once here: workers compiling and writing the cache at the same time crashed
    sa_range(np.array([1, 2, 1], np.uint8), np.array([2, 0], np.int32), np.array([1], np.uint8))
    Parallel(n_jobs=int(os.environ.get("SUBSTR_JOBS", 16)), verbose=5)(delayed(stratum)(n, docs[docs.stratum == n][["text", "label", "split"]], cats, rows, path) for n in names)
    parts = [(cats.index(n), pd.read_parquet(f"{W}/substr_parts/{cats.index(n)}.parquet")) for n in names]
    keep = [(i, d) for i, d in parts if len(d)]
    out = pd.concat([d for _, d in keep], ignore_index=True)
    out.to_parquet(f"{W}/substr_candidates.parquet")
    z = [np.load(f"{W}/substr_parts/{i}.npz") for i, _ in keep]
    np.savez_compressed(f"{W}/substr_counts.npz", strata=np.array(cats), **{k: np.concatenate([x[k] for x in z]) for k in ("fire_val", "ai_val", "fire_test", "ai_test")})
    print(len(out), "measured on val;", int(out.passes.sum()), "pass the gates;", int(out.replicates.sum()), "replicate on test")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
