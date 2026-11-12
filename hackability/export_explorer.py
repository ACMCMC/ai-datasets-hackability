import difflib
import glob
import gzip
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch

from hackability.concepts import strata_of
from hackability.data import CFG
from hackability.split import load as load_split

W = CFG["work_dir"]
OUT = f"{W}/explorer"
KINDS = ["content", "format", "template", "mixed"]
N_POS, N_NEG = 3, 2      # documents per split and label: top-activating, and random non-firing documents of the same stratum
TOP_STRATA, MAX_SLICES = 10, 400  # activation slices per bar: one per document, or 400 equal-mass quantiles when a class has more documents
MIN_SKEW_EXAMPLES = 0.2  # concepts below this val skew get no example documents (keeps the page small)
SHARD = 1000
APP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app")
APP = f"{APP_DIR}/public/data"      # Part A: the public site reads these gzipped files
LOCAL = f"{APP_DIR}/local/data"     # Parts B and C: only the local build (`npm run dev:full`, `npm run build:full`) serves these
LOCAL_FILES = {"detectors.json", "removal.json", "why.json", "strata_ft.json", "ds_sweep.json", "ds_features.json", "ds_artifact.json", "ds_tags.json"}


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(f"{OUT}/docs")
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "dataset", "domain", "label"])
    st = strata_of(docs)
    names, code, y, sp = list(st.cat.categories), st.cat.codes.to_numpy(), docs.label.to_numpy(), load_split()
    stats = pd.read_parquet(f"{W}/autointerp.parquet").sort_index()
    S = len(names)
    pooled = torch.load(f"{W}/activations.pt", weights_only=False)["pooled"]
    ev = torch.load(f"{W}/evidence.pt", weights_only=False)
    md, m0, m1 = (ev["meta"][k].to_numpy() for k in ("doc", "c0", "c1"))
    fired = (pooled > 0).numpy()
    rng = np.random.default_rng(CFG["seed"])

    strata = []
    cov = pd.read_parquet(f"{W}/contamination_strata.parquet").set_index("stratum") if os.path.exists(f"{W}/contamination_strata.parquet") else None
    for i, s in enumerate(names):
        m = code == i
        strata.append({"name": s, **{f"n_{k}": int((m & (sp == j)).sum()) for j, k in ((1, "val"), (2, "test"))},
                       **{f"base_{k}": round(float(y[m & (sp == j)].mean()), 4) for j, k in ((1, "val"), (2, "test"))},
                       "cov_test": round(float(cov.loc[s, "coverage_test"]), 4) if cov is not None else 0, "n_art_default": int(cov.loc[s, "n_concepts"]) if cov is not None else 0})
    ft = {}
    if os.path.exists(f"{W}/ft_edited.parquet"):
        e, r, sh = (pd.read_parquet(f"{W}/{n}.parquet") for n in ("ft_edited", "ft_results", "control_shortfall"))
        for s_ in names:
            if s_ in e.index and s_ in r.index:
                x, y_ = e.loc[s_], r.loc[s_]
                num = lambda v: None if pd.isna(v) else round(float(v), 4)  # strata with too few edited documents of a class have no estimate: null, never NaN (invalid JSON)
                ft[s_] = {k: num(x[k]) for k in ("n_edited", "n_human", "n_ai", "flag_ai_orig", "flag_ai_clean", "flag_ai_random", "flag_human_orig", "flag_human_clean", "flag_human_random",
                                                           "shift_ai_diff", "shift_ai_diff_lo", "shift_ai_diff_hi", "shift_human_diff", "shift_human_diff_lo", "shift_human_diff_hi")}
                ft[s_].update({k: num(y_[k]) for k in ("auc_orig", "auc_d_clean_vs_random", "auc_d_clean_vs_random_lo", "auc_d_clean_vs_random_hi")})
                ft[s_]["dropped"] = int(sh.short[s_])
    json.dump([ft.get(st_["name"]) for st_ in strata], open(f"{OUT}/strata_ft.json", "w"), separators=(",", ":"), allow_nan=False)
    onehot = np.zeros((len(docs), S), dtype=np.float32)
    onehot[np.arange(len(docs)), code] = 1
    fire, ai = {}, {}
    for j, k in ((1, "val"), (2, "test")):
        o = onehot * (sp == j)[:, None]
        fire[k], ai[k] = (o.T @ fired).astype(int).T, (o.T @ (fired * y[:, None])).astype(int).T

    ids = stats.index.to_numpy()
    cols = {"id": ids.tolist(), "stratum": stats.top_code.astype(int).tolist(), "n_fire": stats.n_fire.astype(int).tolist(), "entropy": stats.entropy.round(4).tolist(),
            "kind": [KINDS.index(k) if isinstance(k, str) else -1 for k in stats.kind], "desc": [d if isinstance(d, str) else "" for d in stats.description],
            "quotes_ok": stats.quotes_ok.fillna(True).astype(int).tolist(), "fidelity": stats.fidelity.fillna(-1).round(3).tolist(),
            "look": [{"first": 1, "second": 2}.get(x, 0) for x in stats.source]}
    for k, suf in (("val", ""), ("test", "_te")):
        cols[f"n_in_{k}"] = stats["n_in" + suf].astype(int).tolist()
        cols[f"ai_{k}"] = stats["ai_frac_top" + suf].round(4).tolist()
        cols[f"base_{k}"] = stats["base_top" + suf].round(4).tolist()
        cols[f"out_{k}"] = stats["out_skew" + suf].round(4).tolist()
        cols[f"outlo_{k}"] = stats["out_skew_lo" + suf].round(4).tolist()
        cols[f"nout_{k}"] = stats["n_out" + suf].astype(int).tolist()
    json.dump({"strata": strata, "cols": cols, "fire_val": fire["val"][ids].tolist(), "ai_val": ai["val"][ids].tolist(), "fire_test": fire["test"][ids].tolist(),
               "ai_test": ai["test"][ids].tolist(), "defaults": {"min_skew": CFG["contamination"]["min_skew"], "max_out_ratio": CFG["contamination"]["max_out_ratio"],
                                                                 "min_fire": CFG["contamination"]["min_fire"]}}, open(f"{OUT}/concepts.json", "w"), separators=(",", ":"), allow_nan=False)

    # which test documents of its dominant stratum each template/format concept fires in (the Strata tab recomputes contamination live from the sliders); documents are numbered within their stratum's test split
    test_of = [np.flatnonzero((code == i) & (sp == 2)) for i in range(S)]
    cov = {"y": ["".join(map(str, y[t])) for t in test_of], "fire": {}}
    for r, c in enumerate(ids):
        if stats.kind.iat[r] in ("template", "format"):
            hit = np.flatnonzero(fired[test_of[int(stats.top_code.iat[r])], c])
            cov["fire"][r] = np.diff(hit, prepend=0).tolist()
    json.dump(cov, open(f"{OUT}/coverage.json", "w"), separators=(",", ":"), allow_nan=False)

    # example documents: role 0 = fires (top activating, highlighted span), role 1 = does not fire (random); per split and label
    skew = (stats.ai_frac_top - stats.base_top).abs().to_numpy()
    ex, need = {}, set()
    for r, c in enumerate(ids):
        if skew[r] < MIN_SKEW_EXAMPLES or stats.n_in.iat[r] < CFG["contamination"]["min_fire"]:
            continue
        s, rows = int(stats.top_code.iat[r]), []
        for j in (0, 1):                      # 0 val, 1 test
            for l in (0, 1):
                seen = set()
                for v, i in zip(ev["V"][c, j, l].tolist(), ev["I"][c, j, l].tolist()):
                    d = int(md[i])
                    if v <= 0 or d in seen or len(seen) >= N_POS:
                        continue
                    seen.add(d)
                    a, b = int(m0[i]), int(m1[i])
                    lo = max(0, a - 80)
                    rows.append([d, 0, j, l, round(v, 3), a, b, docs.text.iat[d][lo:b + 80], a - lo, b - lo])
                pool = np.flatnonzero((code == s) & (sp == j + 1) & (y == l) & ~fired[:, c])
                for d in rng.choice(pool, size=min(N_NEG, len(pool)), replace=False) if len(pool) else []:
                    rows.append([int(d), 1, j, l, 0, -1, -1, docs.text.iat[int(d)][:240], -1, -1])
        ex[int(c)] = rows
        need.update(x[0] for x in rows)
    open(f"{OUT}/examples.json", "w", encoding="utf-8").write(json.dumps(ex, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("\ufffd", ""))
    by = {}
    for d in sorted(need):
        by.setdefault(d // SHARD, {})[d] = [int(y[d]), int(code[d]), docs.text.iat[d]]
    for k, v in by.items():  # the publisher rejects U+FFFD, which a few source documents contain
        open(f"{OUT}/docs/{k}.json", "w", encoding="utf-8").write(json.dumps(v, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("\ufffd", ""))
    tot = sum(os.path.getsize(f"{OUT}/docs/{k}.json") for k in by)
    print("concepts", len(ids), "with examples", len(ex), "documents", len(need), "shards", len(by), "docs MB", round(tot / 1e6, 1),
          f"concepts.json MB", round(os.path.getsize(f"{OUT}/concepts.json") / 1e6, 1), "examples.json MB", round(os.path.getsize(f"{OUT}/examples.json") / 1e6, 1))


def activations():
    """Per concept: lo and hi, the smallest and largest positive activation over all documents (every stratum and split), and for its TOP_STRATA strata with the most firing test documents the activation of
    each firing document per class (sorted; a bar with more than MAX_SLICES documents keeps equal-mass quantiles)."""
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st = strata_of(docs)
    S, code, y, sp = len(st.cat.categories), st.cat.codes.to_numpy(), docs.label.to_numpy(), load_split()
    ids = pd.read_parquet(f"{W}/autointerp.parquet").sort_index().index.to_numpy()
    pooled = torch.load(f"{W}/activations.pt", weights_only=False)["pooled"]
    lo, hi = torch.full((len(ids),), float("inf")), torch.zeros(len(ids))
    for a in range(0, len(pooled), 50000):
        x = pooled[a:a + 50000][:, torch.from_numpy(ids)].float()
        hi = torch.maximum(hi, x.max(0).values)
        lo = torch.minimum(lo, torch.where(x > 0, x, torch.tensor(float("inf"))).min(0).values)
    test_idx = np.flatnonzero(sp == 2)
    key = code[test_idx].astype(np.int64) * 2 + y[test_idx].astype(np.int64)  # the category codes are int8 and 2 * 70 strata overflows it
    sub = pooled[torch.from_numpy(test_idx)][:, torch.from_numpy(ids)].T.contiguous()
    acts = {}
    for r, c in enumerate(ids):
        col = sub[r].float().numpy()
        hit = np.flatnonzero(col > 0)
        if not len(hit):
            continue
        k, v = key[hit], col[hit]
        o = np.lexsort((v, k))
        k, v = k[o], v[o]
        tot = np.bincount(k // 2, minlength=S)
        bars = []
        for t in np.argsort(-tot)[:TOP_STRATA]:
            if tot[t] == 0:
                break
            two = []
            for lab in (0, 1):
                a, b = np.searchsorted(k, [t * 2 + lab, t * 2 + lab + 1])
                x = v[a:b]
                if len(x) > MAX_SLICES:
                    x = x[((np.arange(MAX_SLICES) + 0.5) / MAX_SLICES * len(x)).astype(int)]
                two.append([round(float(z), 1) for z in x])
            bars.append([int(t)] + two)
        acts[int(c)] = {"lo": round(float(lo[r]), 2), "hi": round(float(hi[r]), 2), "bars": bars}
    json.dump(acts, open(f"{OUT}/activations.json", "w"), separators=(",", ":"), allow_nan=False)
    print("activations", len(acts))


def clusters():
    """Canonical artifacts: the clusters of artifact concepts (hackability.artifact_clusters), their type, name and held-out numbers; plus, for every concept row, the canonical artifact it belongs to."""
    c = pd.read_parquet(f"{W}/artifact_clusters.parquet")
    a = pd.read_parquet(f"{W}/artifacts_A_clustered.parquet")
    names = list(strata_of(pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain"])).cat.categories)
    num = lambda v: None if pd.isna(v) else round(float(v), 4)
    out = []
    for cid, r in c.iterrows():
        out.append({"id": int(cid), "type": r.family, "name": r["name"], "desc": r.description, "quotes_ok": bool(r.quotes_ok), "stratum": names.index(r.stratum), "n": int(r.n_concepts),
                    "concepts": json.loads(r.concepts), "rep": int(r.representative), "fine": len(json.loads(r.fine)),
                    **{k: num(r[k]) for k in ("coverage_val", "coverage_test", "cov_lo_test", "cov_hi_test", "ai_val", "ai_test", "ai_lo_test", "ai_hi_test", "base_ai_test", "skew_val", "skew_test")},
                    "repl": bool(r.replicates), "n_test": int(r.n_test), "covered_test": int(r.covered_test)})
    open(f"{OUT}/clusters.json", "w", encoding="utf-8").write(json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("\ufffd", ""))
    cl = a.cluster_canonical.astype(int).to_dict()
    d = json.load(open(f"{OUT}/concepts.json"))
    d["cols"]["cluster"] = [cl.get(int(i), -1) for i in d["cols"]["id"]]
    open(f"{OUT}/concepts.json", "w").write(json.dumps(d, separators=(",", ":"), allow_nan=False))
    print("clusters", len(out), "types", len({x["type"] for x in out}))


def removal_examples():
    """A few edited test documents per stratum: the characters deleted by the artifact removal, the characters deleted by the random control, and the fine-tuned model's logit margin
    (mean over the 3 seeds) for the original, the artifact-removed and the control text."""
    ev = pd.read_parquet(f"{W}/eval_sets.parquet")
    ev = ev[ev.hit & (ev.n_removed_random >= ev.n_removed) & (ev.text_clean.str.replace(r"\s", "", regex=True).str.len() >= 20)]
    runs = []
    for d in sorted({p.split("/")[-1].rsplit("_", 1)[0] for p in glob.glob(f"{W}/scores/ft-s*_*.parquet")}):
        sc = pd.concat(pd.read_parquet(p) for p in glob.glob(f"{W}/scores/{d}_*.parquet"))
        runs.append(sc.pivot(index="doc", columns="cond", values="score"))
    margin = sum(runs) / len(runs)
    rng = np.random.default_rng(CFG["seed"])

    def spans(a, b):
        return [[int(i1), int(i2)] for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag in ("delete", "replace")]
    out = {}
    for st_, g in ev.groupby("stratum"):
        pick = []
        for lab in (0, 1):
            h = g[g.label == lab]
            pick += list(h.iloc[rng.permutation(len(h))[:2]].itertuples()) if len(h) else []
        out[st_] = [{"label": int(r.label), "text": r.text, "art": spans(r.text, r.text_clean), "rnd": spans(r.text, r.text_random),
                     "margin": [round(float(margin.loc[r.doc, c]), 2) for c in ("orig", "clean", "random")]} for r in pick]
    open(f"{OUT}/removal.json", "w", encoding="utf-8").write(json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("\ufffd", ""))
    print("removal examples", sum(len(v) for v in out.values()), "documents in", len(out), "strata")


def detectors():
    """The edited-document comparison of Parts B and C for every protocol that was scored: per group of detectors and per detector, as the Detectors tab shows it."""
    from hackability.results import PROTOCOLS
    num = lambda v: 0.0 if pd.isna(v) else round(float(v), 4)
    out = []
    for tag, name in PROTOCOLS:
        f = f"{W}/detector_edited{'_' + tag if tag else ''}.parquet"
        if not os.path.exists(f):
            continue
        e = pd.read_parquet(f)
        rows = []
        for g, r in e.iterrows():
            rows.append({"g": g, "det": g.startswith("detector: "), "n": int(r.n_edited_docs),
                         **{k: num(r[k]) for k in ("shift_ai_diff", "shift_ai_diff_lo", "shift_ai_diff_hi", "shift_human_diff", "shift_human_diff_lo", "shift_human_diff_hi", "flag_ai_orig", "flag_ai_clean", "flag_ai_random", "auc_orig", "auc_clean", "auc_random", "auc_diff", "auc_diff_lo", "auc_diff_hi")}})
        out.append({"name": name, "rows": rows})
    open(f"{OUT}/detectors.json", "w", encoding="utf-8").write(json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    print("detector protocols", len(out))


def follow_up():
    """Once they exist, the train-time ablation and leave-one-dataset-out tables, as blocks of a title, a note, columns and rows."""
    blocks = []
    for name, title in (("ablation_values", "Training on cleaned text (ablation)"), ("lodo", "Leave-one-dataset-out")):
        if os.path.exists(f"{W}/{name}.parquet"):
            v = pd.read_parquet(f"{W}/{name}.parquet")
            if name == "ablation_values" and "scope" not in v:  # the file of an older run
                continue
            if name == "ablation_values":
                v = v[v.scope == "edited"]
                v = v.assign(r=[f"{x.value:.3f} ({x.lo:.3f}, {x.hi:.3f})" for x in v.itertuples()]).pivot_table(index=["trained_on", "metric"], columns="scored_on", values="r", aggfunc="first")
            else:
                v = v.assign(r=[f"{x.value:+.3f}" if x.trained == "clean minus orig" else f"{x.value:.3f}" for x in v.itertuples()]).pivot_table(index=["held_out", "metric"], columns="trained", values="r", aggfunc="first")
            blocks.append({"title": title, "note": "Scored on the edited test documents (ablation) or the left-out dataset (leave-one-dataset-out). Intervals are in the report.", "cols": ["row"] + list(v.columns), "rows": [[" / ".join(i)] + list(r) for i, r in zip(v.index, v.values)]})
    open(f"{OUT}/why.json", "w", encoding="utf-8").write(json.dumps(blocks, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    print("follow-up blocks", len(blocks))


def substrings():
    """Adds the shared-substring findings (hackability.substr, ranked and grouped by hackability.substr_rank) to the concept table next to the SAE concepts: one row per group, represented by its best string, with
    the same statistics (counts per stratum on val and test, skew inside and elsewhere), a canonical-artifact entry, example documents and the documents' firing for the Strata tab. Run after clusters(); idempotent."""
    from hackability.concepts import dispersion, out_skew
    g = pd.read_pickle(f"{W}/substr_groups.pkl")
    c = pd.read_parquet(f"{W}/substr_scored.parquet").set_index("row")
    z = np.load(f"{W}/substr_counts.npz")
    d = json.load(open(f"{OUT}/concepts.json"))
    cats = [x["name"] for x in d["strata"]]
    assert cats == list(z["strata"])
    S, cols = len(cats), d["cols"]
    n_sae = len(cols["id"]) if "src" not in cols else cols["src"].index(1) if 1 in cols["src"] else len(cols["id"])
    for k in list(cols):  # drop the rows of an earlier run
        cols[k] = cols[k][:n_sae]
    cols["src"] = [0] * n_sae
    cols["judge"] = [0] * n_sae  # the judge's tag of a shared substring: 0 none, 1 artifact, 2 not artifact, 3 the two passes disagreed
    for k in ("fire_val", "ai_val", "fire_test", "ai_test"):
        d[k] = d[k][:n_sae]
    sel = g.row.to_numpy()
    fv, av, ft, at = (z[k][sel].astype(float) for k in ("fire_val", "ai_val", "fire_test", "ai_test"))  # [groups, strata]
    top = np.array([cats.index(x) for x in g.stratum])
    n, ar = len(g), np.arange(len(g))
    base = {sp: np.array([x[f"base_{sp}"] for x in d["strata"]]) for sp in ("val", "test")}
    stats = {}
    for sp, f_, a_ in (("val", fv, av), ("test", ft, at)):
        o = pd.DataFrame({"ai_frac_top": a_[ar, top] / np.maximum(f_[ar, top], 1), "base_top": base[sp][top]})
        stats[sp] = out_skew(o, f_.T, a_.T, base[sp], top, ar, cats)
    disp = dispersion(fv.T, np.array([x["n_val"] for x in d["strata"]], float), CFG["dispersion"]["pseudo_count"])
    new = {"id": (100000 + ar).tolist(), "stratum": top.tolist(), "n_fire": (fv.sum(1) + ft.sum(1)).astype(int).tolist(), "entropy": disp.entropy.round(4).tolist(), "kind": [-1] * n, "desc": g.string.tolist(),
           "quotes_ok": [1] * n, "fidelity": [-1] * n, "look": [0] * n, "cluster": (1000 + ar).tolist(), "src": [1] * n}
    for sp, k in (("val", "val"), ("test", "test")):
        f_ = fv if sp == "val" else ft
        new[f"n_in_{k}"] = f_[ar, top].astype(int).tolist()
        new[f"ai_{k}"] = stats[sp].ai_frac_top.round(4).tolist()
        new[f"base_{k}"] = stats[sp].base_top.round(4).tolist()
        new[f"out_{k}"] = stats[sp].out_skew.round(4).tolist()
        new[f"outlo_{k}"] = stats[sp].out_skew_lo.round(4).tolist()
        new[f"nout_{k}"] = stats[sp].n_out.astype(int).tolist()
    jd, reasons = [0] * n, {}
    if os.path.exists(f"{W}/substr_tags.json"):  # hackability.substr_tag
        t = json.load(open(f"{W}/substr_tags.json"))
        jd = [{"artifact": 1, "not artifact": 2, "disagree": 3}[x] for x in t["tag"]]
        reasons = {str(100000 + k): [t["reason_0"][k], t["reason_1"][k]] for k in range(n)}
    new["judge"] = jd
    open(f"{OUT}/substr_reasons.json", "w", encoding="utf-8").write(json.dumps(reasons, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("\ufffd", ""))
    for k in cols:
        cols[k] += new[k]
    d["fire_val"] += fv.astype(int).tolist()
    d["ai_val"] += av.astype(int).tolist()
    d["fire_test"] += ft.astype(int).tolist()
    d["ai_test"] += at.astype(int).tolist()
    json.dump(d, open(f"{OUT}/concepts.json", "w"), separators=(",", ":"), allow_nan=False)

    wilson = lambda k, m: (lambda p, z_: ((p + z_ * z_ / (2 * m) - z_ * np.sqrt(p * (1 - p) / m + z_ * z_ / (4 * m * m))) / (1 + z_ * z_ / m), (p + z_ * z_ / (2 * m) + z_ * np.sqrt(p * (1 - p) / m + z_ * z_ / (4 * m * m))) / (1 + z_ * z_ / m)))(k / m, 1.96) if m else (None, None)
    cl = [x for x in json.load(open(f"{OUT}/clusters.json")) if x["id"] < 1000]
    sk_v = (stats["val"].ai_frac_top - stats["val"].base_top).to_numpy()
    sk_t = (stats["test"].ai_frac_top - stats["test"].base_top).to_numpy()
    for k, r in enumerate(g.itertuples()):
        cov_lo, cov_hi = wilson(r.union_test_docs, r.n_test_docs)
        ai_lo, ai_hi = wilson(r.union_test_ai, r.union_test_docs)
        var = json.loads(r.variants)
        cl.append({"id": 1000 + k, "type": "shared substring", "name": r.string[:60], "desc": ("Also: " + " | ".join(v[:40] for v in var)) if var else "", "quotes_ok": True, "stratum": int(top[k]), "n": int(r.n_variants),
                   "concepts": [100000 + k], "rep": 100000 + k, "fine": int(r.n_variants), "coverage_val": None, "coverage_test": round(r.union_test_docs / max(r.n_test_docs, 1), 4), "cov_lo_test": round(cov_lo, 4) if cov_lo is not None else None,
                   "cov_hi_test": round(cov_hi, 4) if cov_hi is not None else None, "ai_val": None, "ai_test": round(r.union_test_ai / r.union_test_docs, 4) if r.union_test_docs else None, "ai_lo_test": round(ai_lo, 4) if ai_lo is not None else None,
                   "ai_hi_test": round(ai_hi, 4) if ai_hi is not None else None, "base_ai_test": None, "skew_val": round(float(sk_v[k]), 4), "skew_test": round(float(sk_t[k]), 4),
                   "repl": bool(np.sign(sk_v[k]) == np.sign(sk_t[k]) and abs(sk_t[k]) >= CFG["contamination"]["min_skew"]), "n_test": int(r.n_test_docs), "covered_test": int(r.union_test_docs)})
    open(f"{OUT}/clusters.json", "w", encoding="utf-8").write(json.dumps(cl, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("\ufffd", ""))

    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "dataset", "domain", "label"])
    st = strata_of(docs)
    code, y, sp = st.cat.codes.to_numpy(), docs.label.to_numpy(), load_split()
    test_of = [np.flatnonzero((code == i) & (sp == 2)) for i in range(S)]
    rng = np.random.default_rng(CFG["seed"] + 5)
    ex = {k: v for k, v in json.load(open(f"{OUT}/examples.json")).items() if int(k) < 100000}
    cov = json.load(open(f"{OUT}/coverage.json"))
    cov["fire"] = {k: v for k, v in cov["fire"].items() if int(k) < n_sae}
    need = set()
    for k, r in enumerate(g.itertuples()):
        hit = np.array(r.rep_docs, dtype=int)
        inn = np.flatnonzero((code == top[k]) & (sp > 0))
        rows = []
        for j in (0, 1):
            for l in (0, 1):
                have = hit[(sp[hit] == j + 1) & (y[hit] == l)]
                for dd in rng.choice(have, min(2, len(have)), replace=False) if len(have) else []:
                    t = docs.text.iat[int(dd)]
                    a = t.find(r.string)
                    lo = max(0, a - 80)
                    rows.append([int(dd), 0, j, l, 1.0, a, a + len(r.string), t[lo:a + len(r.string) + 80], a - lo, a - lo + len(r.string)])
                pool = inn[(sp[inn] == j + 1) & (y[inn] == l) & ~np.isin(inn, hit)]
                for dd in rng.choice(pool, min(1, len(pool)), replace=False) if len(pool) else []:
                    rows.append([int(dd), 1, j, l, 0, -1, -1, docs.text.iat[int(dd)][:240], -1, -1])
        ex[str(100000 + k)] = rows
        need.update(x[0] for x in rows)
        th = hit[(sp[hit] == 2) & (code[hit] == top[k])]
        cov["fire"][str(n_sae + k)] = np.diff(np.searchsorted(test_of[top[k]], np.sort(th)), prepend=0).tolist()
    open(f"{OUT}/examples.json", "w", encoding="utf-8").write(json.dumps(ex, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("\ufffd", ""))
    json.dump(cov, open(f"{OUT}/coverage.json", "w"), separators=(",", ":"), allow_nan=False)
    by = {}
    for dd in sorted(need):
        by.setdefault(dd // SHARD, {})[dd] = [int(y[dd]), int(code[dd]), docs.text.iat[dd]]
    for k_, v in by.items():
        f = f"{OUT}/docs/{k_}.json"
        old = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}
        old.update({str(a): b for a, b in v.items()})
        open(f, "w", encoding="utf-8").write(json.dumps(old, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("\ufffd", ""))
    print("substring groups added:", n, "rows now", len(cols["id"]), "documents in examples", len(need))


def publish():
    """Gzip the exported files: Part A into the public data of the app, Parts B and C into its local data."""
    shutil.copy(f"{W}/regexes_export.json", f"{OUT}/regexes.json")
    for f in glob.glob(f"{W}/detectorscope/export/*.json"):  # the interpretable-detector tab (hackability.ds_export, run with the DetectorScope venv)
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
    activations()
    removal_examples()
    clusters()
    substrings()
    detectors()
    follow_up()
    publish()
