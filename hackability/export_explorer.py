"""Data of the explorer, from the work directory: one table of concepts of two sources, the DetectorScope features (statistics on the 20,000-document val and test samples of their caches) and the shared-substring groups (statistics on the
full val and test splits), with the same columns, so both sit in one plane of skew inside and skew elsewhere and are ranked by one score. Also the canonical artifacts (groups of concepts that fire on the same documents), example documents, the judge's
reasons and what the Strata tab needs to count contaminated documents live. Public files go to app/public/data, the files of the Interpretable detector tab (hackability.ds_export) to app/local/data; all gzipped JSON.
Run after the DetectorScope stages, the substring stages and their judge tags."""
import glob
import gzip
import json
import os
import shutil

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from hackability import dedup
from hackability.data import CFG
from hackability.skew import dispersion, out_skew, side, strata_of
from hackability.split import load as load_split

W = CFG["work_dir"]
D = f"{W}/detectorscope"
OUT = f"{W}/explorer"
LAYERS, D_SAE = [7, 13, 17, 22], 16384
K = CFG["contamination"]
MIN_SKEW_EXAMPLES = 0.2  # concepts below this val skew get no example documents (keeps the page small)
N_POS, N_NEG, TOP_GROUP = 2, 1, 150  # example documents per split and class (that fire, that do not), concepts per stratum that are grouped
SHARD = 1000
JUDGE = {"artifact": 1, "not artifact": 2, "disagree": 3}
APP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app")
APP = f"{APP_DIR}/public/data"      # the public site reads these gzipped files
LOCAL = f"{APP_DIR}/local/data"     # the Interpretable detector tab: only the local build (`npm run dev:full`, `npm run build:full`) serves these
LOCAL_FILES = {"ds_sweep.json", "ds_features.json", "ds_artifact.json", "ds_tags.json"}


def dump(obj, name):
    open(f"{OUT}/{name}", "w", encoding="utf-8").write(json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("�", ""))


def wilson(k, m, z=1.96):
    if not m:
        return None, None
    p = k / m
    c, h = p + z * z / (2 * m), z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m))
    return round(float((c - h) / (1 + z * z / m)), 4), round(float((c + h) / (1 + z * z / m)), 4)


def load_csc(split):
    """The max activations of every feature of every layer in each document of a split's sample, as one scipy matrix."""
    blocks = []
    for L in LAYERS:
        p = f"{D}/act_{split}/mmap/layer{L}"
        crow, col, val, shape = (np.load(f"{p}.{k}.npy") for k in ("crow", "col", "val", "shape"))
        blocks.append(sp.csr_matrix((val, col, crow), shape=tuple(int(v) for v in shape)))
    return sp.hstack(blocks, format="csc")


def score(skew, n, out):
    return np.abs(skew) - 1.645 * 0.5 / np.sqrt(np.maximum(n, 1)) - np.maximum(out, 0)


def group(F, rows, order, cut=0.1):
    """Labels of the columns of F (documents x concepts) restricted to the given document rows: concepts whose firing documents overlap by at least 1 - cut of the smaller set (single linkage) are one group."""
    A = F[rows][:, order].astype(np.float32)
    if A.shape[1] < 2:
        return np.ones(A.shape[1], int)
    n = A.sum(0)
    Dm = 1 - (A.T @ A) / np.maximum(np.minimum(n[:, None], n[None, :]), 1)
    np.fill_diagonal(Dm, 0)
    return fcluster(linkage(squareform(np.clip(Dm, 0, None), checks=False), "single"), cut, "distance")


def features(ctx):
    """The DetectorScope features as concept rows: statistics on the val and test samples, the judge's tags, groups of the best per stratum, example documents from the test sample."""
    docs, code, y, cats, S = ctx["docs"], ctx["code"], ctx["y"], ctx["cats"], ctx["S"]
    f = json.load(open(f"{D}/export/ds_features.json"))
    desc = pd.read_parquet(f"{D}/descriptions.parquet")
    tags = json.load(open(f"{D}/export/ds_tags.json"))
    n = len(desc)
    cols_idx = np.array([LAYERS.index(l) * D_SAE + x for l, x in zip(desc.layer, desc.feat)])
    sample = {k: pd.read_parquet(f"{D}/ours_{k}_parquet/train.parquet", columns=["doc"]).doc.to_numpy() for k in ("val", "test")}
    X = {k: load_csc(k)[:, cols_idx].tocsc() for k in sample}
    F = {k: (X[k] > 0).toarray().astype(np.float32) for k in sample}
    yy = {k: y[sample[k]].astype(np.float32) for k in sample}
    cc = {k: code[sample[k]] for k in sample}
    o, *rest = side(F["val"], yy["val"], cc["val"], S)
    vs = out_skew(o, *rest, cats)
    top = o.top_code.to_numpy()
    ot, *rest_t = side(F["test"], yy["test"], cc["test"], S, top=top)
    ts = out_skew(ot, *rest_t, cats)
    fire_v, ai_v = rest[0].T.astype(int), rest[1].T.astype(int)
    fire_t, ai_t = rest_t[0].T.astype(int), rest_t[1].T.astype(int)
    sk = (vs.ai_frac_top - vs.base_top).to_numpy()
    sc = score(sk, vs.n_in.to_numpy(), vs.out_skew.to_numpy())
    cols = {"id": [int(l) * 100000 + int(x) for l, x in zip(desc.layer, desc.feat)], "stratum": top.tolist(), "n_fire": (fire_v.sum(1) + fire_t.sum(1)).tolist(), "entropy": o.entropy.round(4).tolist(),
            "desc": f["terse"], "fidelity": [-1 if v is None else v for v in f["score"]], "src": [0] * n, "judge": [JUDGE[t] for t in tags["tag"]], "cluster": [-1] * n}
    for k, tt in (("val", vs), ("test", ts)):
        cols[f"n_in_{k}"] = tt.n_in.astype(int).tolist()
        cols[f"ai_{k}"] = tt.ai_frac_top.round(4).tolist()
        cols[f"base_{k}"] = tt.base_top.round(4).tolist()
        cols[f"out_{k}"] = tt.out_skew.round(4).tolist()
        cols[f"outlo_{k}"] = tt.out_skew_lo.round(4).tolist()
        cols[f"nout_{k}"] = tt.n_out.astype(int).tolist()
    # the candidates of every stratum (the best by score) and their groups by the val sample documents they fire on; the canonical artifacts are built in main() once the substring groups can join them
    cand, n_cl = {}, 0
    rows_by_s = {s: np.flatnonzero(cc["val"] == s) for s in range(S)}
    rows_t = {s: np.flatnonzero(cc["test"] == s) for s in range(S)}
    for s in range(S):
        mine = np.flatnonzero((top == s) & (sc > 0))
        mine = mine[np.argsort(-sc[mine])][:TOP_GROUP]
        if not len(mine):
            continue
        cand[s] = mine
        lab = group(F["val"], rows_by_s[s], mine)
        for g_ in np.unique(lab):
            for j in mine[lab == g_]:
                cols["cluster"][j] = n_cl
            n_cl += 1
    reasons = {str(cols["id"][i]): {"long": f["long"][i], "reasons": [tags["reason_0"][i], tags["reason_1"][i]]} for i in range(n)}
    # example documents of the test sample: the strongest firing ones per class inside the dominant stratum, and non-firing ones
    import datasets
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sorted(glob.glob(f"{D}/outputs/ours_*/final_model"))[-1])
    arrow = datasets.load_from_disk(f"{D}/act_test")
    hook = {7: 8, 13: 14, 17: 18, 22: 23}
    per_layer = {L: arrow.select_columns([f"model.layers.{hook[L]}_input_sae_acts_post_{k}" for k in ("crow_indices", "col_indices", "values")]) for L in LAYERS}
    rng = np.random.default_rng(CFG["seed"] + 6)
    examples, need = {}, set()
    for j in range(n):
        if abs(sk[j]) < MIN_SKEW_EXAMPLES or vs.n_in.iat[j] < 1:
            continue
        s, L, feat = int(top[j]), int(desc.layer.iat[j]), int(desc.feat.iat[j])
        c = X["test"][:, j]
        idx, val = c.indices, c.data
        inn = cc["test"][idx] == s
        ex = []
        for lab in (0, 1):
            sel = np.flatnonzero(inn & (yy["test"][idx] == lab))
            for q in sel[np.argsort(-val[sel])][:N_POS]:
                r = int(idx[q])
                row = per_layer[L][r]
                crow, col, v = (np.asarray(row[k]).ravel() for k in row)
                pos = np.flatnonzero(col == feat)
                t_ = np.searchsorted(crow, pos, side="right") - 1
                keep = t_ >= 1
                if not keep.any():
                    continue
                pos, t_ = pos[keep], t_[keep]
                best = int(np.argmax(v[pos]))
                text = docs.text.iat[int(sample["test"][r])]
                a, b = tok(text, max_length=1024, truncation=True, return_offsets_mapping=True)["offset_mapping"][int(t_[best])]
                lo = max(0, a - 80)
                ex.append([int(sample["test"][r]), 0, 1, lab, round(float(v[pos][best]), 3), a, b, text[lo:b + 80], a - lo, b - lo])
            pool = np.flatnonzero((cc["test"] == s) & (yy["test"] == lab) & (F["test"][:, j] == 0))
            for r in rng.choice(pool, min(N_NEG, len(pool)), replace=False) if len(pool) else []:
                ex.append([int(sample["test"][r]), 1, 1, lab, 0, -1, -1, docs.text.iat[int(sample["test"][r])][:240], -1, -1])
        examples[str(cols["id"][j])] = ex
        need.update(e[0] for e in ex)
    # where each feature fires among the test sample documents of its stratum, for the Strata tab
    cov_fire = {}
    for j in range(n):
        rt = rows_t[int(top[j])]
        cov_fire[j] = np.diff(np.flatnonzero(F["test"][rt, j] > 0), prepend=0).tolist()
    return {"cols": cols, "fire_val": fire_v, "ai_val": ai_v, "fire_test": fire_t, "ai_test": ai_t, "n_clusters": n_cl, "reasons": reasons, "examples": examples, "need": need, "cov_fire": cov_fire,
            "sample": sample, "F": F, "cand": cand, "top": top, "sample_test": sample["test"], "code_test": cc["test"], "y_test": yy["test"], "score": sc}


def substrings(ctx, n_prev, n_clusters):
    """The shared-substring groups (hackability.substr, substr_rank, substr_tag) as concept rows, appended after the features."""
    docs, code, y, sp_, cats, S = ctx["docs"], ctx["code"], ctx["y"], ctx["split"], ctx["cats"], ctx["S"]
    g = pd.read_pickle(f"{W}/substr_groups.pkl")
    z = np.load(f"{W}/substr_counts.npz")
    assert cats == list(z["strata"])
    sel = g.row.to_numpy()
    fv, av, ft, at = (z[k][sel].astype(float) for k in ("fire_val", "ai_val", "fire_test", "ai_test"))
    top = np.array([cats.index(x) for x in g.stratum])
    n, ar = len(g), np.arange(len(g))
    strata = ctx["strata"]
    base = {k: np.array([x[f"base_{k}"] for x in strata]) for k in ("val", "test")}
    stats = {}
    for k, f_, a_ in (("val", fv, av), ("test", ft, at)):
        o = pd.DataFrame({"ai_frac_top": a_[ar, top] / np.maximum(f_[ar, top], 1), "base_top": base[k][top]})
        stats[k] = out_skew(o, f_.T, a_.T, base[k], top, ar, cats)
    disp = dispersion(fv.T, np.array([x["n_val"] for x in strata], float), CFG["dispersion"]["pseudo_count"])
    tg = json.load(open(f"{W}/substr_tags.json")) if os.path.exists(f"{W}/substr_tags.json") else None
    cols = {"id": (10_000_000 + ar).tolist(), "stratum": top.tolist(), "n_fire": (fv.sum(1) + ft.sum(1)).astype(int).tolist(), "entropy": disp.entropy.round(4).tolist(), "desc": g.string.tolist(), "fidelity": [-1] * n,
            "src": [1] * n, "judge": [JUDGE[t] for t in tg["tag"]] if tg else [0] * n, "cluster": (n_clusters + ar).tolist()}
    for k, f_ in (("val", fv), ("test", ft)):
        cols[f"n_in_{k}"] = f_[ar, top].astype(int).tolist()
        cols[f"ai_{k}"] = stats[k].ai_frac_top.round(4).tolist()
        cols[f"base_{k}"] = stats[k].base_top.round(4).tolist()
        cols[f"out_{k}"] = stats[k].out_skew.round(4).tolist()
        cols[f"outlo_{k}"] = stats[k].out_skew_lo.round(4).tolist()
        cols[f"nout_{k}"] = stats[k].n_out.astype(int).tolist()
    sk_v = (stats["val"].ai_frac_top - stats["val"].base_top).to_numpy()
    sk_t = (stats["test"].ai_frac_top - stats["test"].base_top).to_numpy()
    reasons = {str(10_000_000 + k): {"reasons": [tg["reason_0"][k], tg["reason_1"][k]]} for k in range(n)} if tg else {}
    sample_test, code_test = ctx["sample_test"], ctx["code_test"]
    pos = {int(d): i for i, d in enumerate(sample_test)}
    rows_t = {s: np.flatnonzero(code_test == s) for s in range(S)}
    examples, need, cov_fire = {}, set(), {}
    rng = np.random.default_rng(CFG["seed"] + 5)
    for k, r in enumerate(g.itertuples()):
        hit = np.array(r.rep_docs, dtype=int)
        inn = np.flatnonzero((code == top[k]) & (sp_ > 0))
        ex = []
        for j in (0, 1):
            for lab in (0, 1):
                have = hit[(sp_[hit] == j + 1) & (y[hit] == lab)]
                for dd in rng.choice(have, min(N_POS, len(have)), replace=False) if len(have) else []:
                    t = docs.text.iat[int(dd)]
                    a = t.find(r.string)
                    lo = max(0, a - 80)
                    ex.append([int(dd), 0, j, lab, 1.0, a, a + len(r.string), t[lo:a + len(r.string) + 80], a - lo, a - lo + len(r.string)])
                pool = inn[(sp_[inn] == j + 1) & (y[inn] == lab) & ~np.isin(inn, hit)]
                for dd in rng.choice(pool, min(N_NEG, len(pool)), replace=False) if len(pool) else []:
                    ex.append([int(dd), 1, j, lab, 0, -1, -1, docs.text.iat[int(dd)][:240], -1, -1])
        examples[str(10_000_000 + k)] = ex
        need.update(e[0] for e in ex)
        p_ = np.sort([pos[int(d)] for d in hit if int(d) in pos and code[int(d)] == top[k]])  # sample test documents of the stratum that contain the string
        local = np.searchsorted(rows_t[int(top[k])], p_)
        cov_fire[n_prev + k] = np.diff(local, prepend=0).tolist()
    return {"cols": cols, "fire_val": fv.astype(int), "ai_val": av.astype(int), "fire_test": ft.astype(int), "ai_test": at.astype(int), "groups": g, "top": top, "score": g.score.to_numpy(), "reasons": reasons, "examples": examples, "need": need, "cov_fire": cov_fire}


def build_clusters(cols, cov_fire, y_test, test_rows, score_all, n_old, links, variants, evidence):
    """The canonical artifacts: the groups of one source (cluster ids already in cols) joined across sources by the links (pairs of a feature row and a substring-group cluster), each represented by its member of the best score.
    Coverage, AI share and skew are those of the union of the members on the test sample documents of the stratum. Rewrites cols["cluster"] to the new ids. evidence: rows (feature row, substring row, shared documents, class-adjusted and pooled correlation, firing documents of each) of the linked pairs, kept with the artifact they joined."""
    parent = list(range(n_old))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for row, old in links:
        if cols["cluster"][row] >= 0:
            parent[find(cols["cluster"][row])] = find(old)
    members = {}
    for r, c in enumerate(cols["cluster"]):
        if c >= 0:
            members.setdefault(find(c), []).append(r)
    entries, new_id = [], {}
    for root in sorted(members, key=lambda k: min(members[k])):
        rows = sorted(members[root], key=lambda r: -score_all[r])
        r, s = rows[0], cols["stratum"][rows[0]]
        pos = set()
        for m in rows:
            pos |= set(np.cumsum(cov_fire[m]).tolist()) if cov_fire.get(m) else set()
        n_docs = len(test_rows[s])
        k_cov, k_ai = len(pos), int(sum(int(y_test[test_rows[s]][p]) for p in pos))
        lo, hi = wilson(k_cov, n_docs)
        alo, ahi = wilson(k_ai, k_cov)
        srcs = {cols["src"][m] for m in rows}
        show = lambda m: (json.dumps(cols["desc"][m], ensure_ascii=False) if cols["src"][m] == 1 else cols["desc"][m])[:40]
        also = [show(m) for m in rows[1:6]] or ([v[:40] for v in variants.get(r, [])] if cols["src"][r] == 1 else [])
        mine = set(rows)
        ev = [[cols["id"][e[0]], cols["id"][e[1]], int(e[2]), round(float(e[3]), 3), round(float(e[4]), 3), int(e[5]), int(e[6])] for e in evidence if e[0] in mine]
        sv, st_ = cols["ai_val"][r] - cols["base_val"][r], cols["ai_test"][r] - cols["base_test"][r]
        entries.append({"id": len(entries), "type": "both sources" if len(srcs) == 2 else "shared substring" if srcs == {1} else "DetectorScope feature",
                        "name": (cols["desc"][r] if cols["src"][r] == 0 else json.dumps(cols["desc"][r], ensure_ascii=False))[:60], "desc": ("Also: " + " | ".join(also)) if also else "", "stratum": s, "links": ev, "cov_k": k_cov, "cov_ai": k_ai, "cov_n": n_docs, "n": sum(1 + len(variants.get(m, [])) if cols["src"][m] == 1 else 1 for m in rows),
                        "concepts": [cols["id"][m] for m in rows], "rep": cols["id"][r], "coverage_test": round(k_cov / max(n_docs, 1), 4), "cov_lo_test": lo, "cov_hi_test": hi,
                        "ai_test": round(k_ai / k_cov, 4) if k_cov else None, "ai_lo_test": alo, "ai_hi_test": ahi, "skew_val": round(float(sv), 4),
                        "skew_test": round(float(st_), 4) if cols["n_in_test"][r] else None, "repl": bool(cols["n_in_test"][r] and np.sign(sv) == np.sign(st_) and abs(st_) >= K["min_skew"])})
        for m in rows:
            new_id[m] = len(entries) - 1
    cols["cluster"] = [new_id.get(r, -1) for r in range(len(cols["cluster"]))]
    return entries


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(f"{OUT}/docs")
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "dataset", "domain", "label"])
    st = strata_of(docs)
    cats, code, y, sp_ = list(st.cat.categories), st.cat.codes.to_numpy().astype(int), docs.label.to_numpy(), load_split()
    S = len(cats)
    sample = {k: pd.read_parquet(f"{D}/ours_{k}_parquet/train.parquet", columns=["doc"]).doc.to_numpy() for k in ("val", "test")}
    strata = []
    for i, s in enumerate(cats):
        m = code == i
        row = {"name": s}
        for j, k in ((1, "val"), (2, "test")):
            row[f"n_{k}"] = int((m & (sp_ == j)).sum())
            row[f"base_{k}"] = round(float(y[m & (sp_ == j)].mean()), 4)
            ms = code[sample[k]] == i
            row[f"n_{k}_s"] = int(ms.sum())  # the DetectorScope features are measured on the samples
        strata.append(row)
    ctx = {"docs": docs, "code": code, "y": y, "split": sp_, "cats": cats, "S": S, "strata": strata}
    a = features(ctx)
    n_feat, n_cl = len(a["cols"]["id"]), a["n_clusters"]
    b = substrings({**ctx, "sample_test": a["sample_test"], "code_test": a["code_test"]}, n_feat, n_cl)
    cols = {k: a["cols"][k] + b["cols"][k] for k in a["cols"]}
    # one finding found by both sources is one canonical artifact: link the features and the substring groups that fire on the same documents
    g = b["groups"]
    P = dedup.pair_stats(a["F"], a["sample"], code, y, a["cand"], g, b["top"], S)
    E = dedup.edges(P)
    sw = dedup.sweep(P, n_feat, len(g))
    sw.to_parquet(f"{W}/dedup_sweep.parquet")
    test_rows = [np.flatnonzero(a["code_test"] == s) for s in range(S)]
    clusters = build_clusters(cols, {**a["cov_fire"], **b["cov_fire"]}, a["y_test"], test_rows, np.concatenate([a["score"], b["score"]]), n_cl + len(g),
                              list(zip(E.f.to_numpy(), n_cl + E.g.to_numpy())), {n_feat + k: json.loads(v) for k, v in enumerate(g.variants)},
                              [(f, n_feat + k, sh, rc, rp, na, nb) for f, k, sh, rc, rp, na, nb in zip(E.f, E.g, E.shared, E.r_class, E.r_pooled, E.nA, E.nB)])
    dump({"strata": strata, "cols": cols, "fire_val": a["fire_val"].tolist() + b["fire_val"].tolist(), "ai_val": a["ai_val"].tolist() + b["ai_val"].tolist(), "fire_test": a["fire_test"].tolist() + b["fire_test"].tolist(),
          "ai_test": a["ai_test"].tolist() + b["ai_test"].tolist(), "defaults": {"min_skew": K["min_skew"]}}, "concepts.json")
    dump(clusters, "clusters.json")
    dump({**a["reasons"], **b["reasons"]}, "reasons.json")
    dump({**a["examples"], **b["examples"]}, "examples.json")
    dump({"y": ["".join(str(int(v)) for v in a["y_test"][r]) for r in test_rows], "fire": {str(k): v for k, v in {**a["cov_fire"], **b["cov_fire"]}.items()}}, "coverage.json")
    by = {}
    for d in sorted(a["need"] | b["need"]):
        by.setdefault(d // SHARD, {})[d] = [int(y[d]), int(code[d]), docs.text.iat[d]]
    for k, v in by.items():
        dump(v, f"docs/{k}.json")
    print("concepts", len(cols["id"]), "(features", n_feat, ", substring groups", len(b["cols"]["id"]), ") canonical artifacts", len(clusters), "of which found by both sources", sum(c["type"] == "both sources" for c in clusters), "linked pairs", len(E), "documents in examples", sum(len(v) for v in by.values()))
    publish()


def publish():
    """Gzip the exported files: the public ones into the app's public data, those of the Interpretable detector tab into its local data."""
    for f in glob.glob(f"{D}/export/ds_*.json"):
        if os.path.basename(f) in LOCAL_FILES:
            shutil.copy(f, OUT)
    for d in (APP, LOCAL):
        shutil.rmtree(d, ignore_errors=True)
    for f in glob.glob(f"{OUT}/**/*.json", recursive=True):
        rel = os.path.relpath(f, OUT)
        dst = f"{LOCAL if rel in LOCAL_FILES else APP}/{rel}.gz"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(f, "rb") as a, gzip.open(dst, "wb", 9) as b:
            shutil.copyfileobj(a, b)
    mb = lambda d: round(sum(os.path.getsize(f) for f in glob.glob(f"{d}/**/*.gz", recursive=True)) / 1e6, 1)
    print("public data MB", mb(APP), "local data MB", mb(LOCAL))


if __name__ == "__main__":
    main()
