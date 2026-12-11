"""Data of the explorer, from the annotation study (annotations/round4/all) and the DetectorScope features, as gzipped JSON in app/public/data:
 artifacts.json.gz: the artifacts that stage 2 kept, shortlisted by stage 1 (description, causes, regular expression, validation scores if canonical, matched val documents) and their stage 3 groups.
 overview.json.gz: the numbers of the stages, one point per annotated feature (skew, concentration, stage 1 label, stage 2 verdict), the strata and the instructions given to the models.
 reasons.json.gz: the stage 1 reason of every point. contamination.json.gz, matrices.json.gz: the contamination counts and the overlaps inside groups.
 evidence/, strata/, stage2/ (shards of SHARD points, aligned with the points): what the stage 1 judge read, where each feature fires, and for every feature that went through stage 2 its rounds with the reasoning and reply of the model, the validation disagreements and the closest artifacts.
Run after annotations.extract (--step run and final), annotations.stage3 (--step match and cluster) and annotations.validate: python -m hackability.export_explorer"""
import gzip
import json
import os
import random
from collections import Counter

import numpy as np
import pandas as pd
import regex
import scipy.sparse as sp
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from annotations.extract import CORPUS, FOLDER, load_split
from annotations.fresh import record
from annotations.plot_skew import load as plot_data, regions_concentration
from annotations.settings import HERE
from annotations.stats import wilson
from annotations.validate import PROMPT as VALIDATION_PROMPT
from hackability.data import CFG

W        = CFG["work_dir"]
OUT      = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "public", "data")
EXAMPLES = 3                 # matched val documents shown per artifact
BEFORE, AFTER = 150, 250     # characters of context around the match
SHARD    = 50                # points per file of evidence/, strata/ and stage2/
DISAGREE = 3                 # validation documents shown per kind of disagreement
NEIGHBOURS = 5
CAPS     = [0.01, 0.05, 0.2, 1.0]   # contamination counted with the artifacts that match at most this share of the val documents
BINS, TOP_STRATA = 64, 10    # activation bins per class (log scale), strata kept per feature in the where-it-fires bars
VERDICTS = {"artifact": 1, "not_artifact": 2, "failed": 3}
read     = lambda name: [json.loads(line) for line in open(f"{FOLDER}/{name}")]


def texts_of(split):
    doc = pd.read_parquet(f"{W}/detectorscope/ours_{split}_parquet/train.parquet", columns=["doc"]).doc.to_numpy()
    return pd.read_parquet(f"{W}/samples.parquet", columns=["text"]).iloc[doc].text.tolist()


def denan(x):
    # NaN (a recall without any positive document) is not JSON: None instead
    if isinstance(x, float):
        return None if x != x else x
    if isinstance(x, dict):
        return {k: denan(v) for k, v in x.items()}
    return [denan(v) for v in x] if isinstance(x, (list, tuple)) else x


def write(obj, name):
    os.makedirs(os.path.dirname(f"{OUT}/{name}.json.gz"), exist_ok=True)
    with gzip.open(f"{OUT}/{name}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(denan(obj), f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def shards(name, rows):
    # rows in shards of SHARD, file k holds rows k * SHARD to (k + 1) * SHARD
    for k in range(0, len(rows), SHARD):
        write(rows[k:k + SHARD], f"{name}/{k // SHARD}")


def evidence(plot):
    # what the stage 1 judge read for every annotated feature, in the order of the plot's points: [text, activation, stratum skew, stratum share, stratum] per human and AI example
    items = {x["id"]: x for x in json.load(open(f"{FOLDER}/items.json"))["items"]}
    return [{who: [[e["text"], e["act_z"], e["stratum_skew"], e["stratum_share"], e["stratum"]] for e in items[k][who]] for who in ("human", "ai")} for k in plot["keys"]]


def sparse(bins):
    # [bin, documents] for the bins that are not empty
    return [[int(b), int(bins[b])] for b in np.flatnonzero(bins)]


def where_it_fires(plot):
    # per feature, for the TOP_STRATA strata with the most firing val documents: the firing documents by class and by activation (BINS bins of equal width on a log scale between the feature's weakest and strongest activation, only the non-empty ones)
    load_split(split="val")
    c, rows = CORPUS["val"], []
    code = c["code"].astype(np.int64)   # stored as int8, which would overflow below
    S = len(c["names"])
    for layer, feature in plot["ids"]:
        m = c["csc"][layer]
        part = slice(m.indptr[feature], m.indptr[feature + 1])
        docs, vals = m.indices[part][m.data[part] > 0], m.data[part][m.data[part] > 0]
        edges = np.geomspace(vals.min(), vals.max(), BINS + 1)
        bins = np.clip(np.digitize(vals, edges[1:-1]), 0, BINS - 1)
        counts = np.bincount((code[docs] * 2 + c["label"][docs]) * BINS + bins, minlength=S * 2 * BINS).reshape(S, 2, BINS)
        total = counts.sum((1, 2))
        top = [int(t) for t in np.argsort(-total, kind="stable")[:TOP_STRATA] if total[t] > 0]
        rows.append({"n": int(len(docs)), "bins": BINS, "range": [round(float(vals.min()), 2), round(float(vals.max()), 2)], "strata": [[t, int(total[t]), sparse(counts[t, 0]), sparse(counts[t, 1])] for t in top]})
    return rows, {"names": c["names"], "docs": np.bincount(c["code"], minlength=S).tolist()}


def text_ci(hit, size, groups, rng, draws=1000):
    # 95% bootstrap interval of matched characters over total characters, resampling the documents of each (group, class); `hit` is [cap][document], `groups` maps a name to the document indices of class 0 and of class 1
    out = {}
    for name, classes in groups.items():
        out[name] = [[None] * 2 for _ in hit]
        for c, i in enumerate(classes):
            r = rng.integers(0, max(len(i), 1), size=(draws, len(i)))
            for k, h in enumerate(hit):
                out[name][k][c] = np.percentile(h[i][r].sum(1) / size[i][r].sum(1), [2.5, 97.5]).round(5).tolist() if len(i) else [0, 0]
    return out


def contamination(ids, matches, clusters, test):
    # contamination of the TEST documents. A document is contaminated when it matches the regular expression of at least one canonical artifact (the canonical artifact of a group of near-duplicates). Some expressions match almost every document, so the counts are also made
    # ignoring the artifacts that match more than a given share of all val documents (CAPS; the cap is decided on val, `matches` is the val matrix); `hit[k]` is [stratum][class] test documents contaminated with the artifacts of val prevalence up to CAPS[k], `cells` the test documents each artifact matches by stratum and class
    # the same in characters (`chars`, `hit_chars`, the characters of `cells` as the last two numbers; from stage3 --step test) with a 95% bootstrap interval over documents per dataset and per stratum (`ci_chars[level][name][cap][class]`)
    c, canon = CORPUS["test"], sorted(clusters["levels"]["variant"]["canonical"].values())
    S, cell = len(c["names"]), c["code"].astype(np.int64) * 2 + c["label"]
    M = sp.csr_matrix((test["match_data"], test["match_indices"], test["match_indptr"]), shape=tuple(test["shape"]))
    docs = np.bincount(cell, minlength=S * 2).reshape(S, 2)
    per = [np.bincount(cell[M.indices[M.indptr[k]:M.indptr[k + 1]]], minlength=S * 2).reshape(S, 2) for k in range(len(canon))]
    prevalence = np.diff(matches[canon].tocsr().indptr) / matches.shape[1]
    hit = [np.bincount(cell[np.asarray(M[np.flatnonzero((prevalence > 0) & (prevalence <= cap))].sum(0)).ravel() > 0], minlength=S * 2).reshape(S, 2).tolist() for cap in CAPS]
    size = np.array([len(t) for t in c["text"]])
    A = sp.csr_matrix((test["data"], test["indices"], test["indptr"]), shape=tuple(test["shape"]))
    per_chars = [np.bincount(cell[A.indices[A.indptr[k]:A.indptr[k + 1]]], weights=A.data[A.indptr[k]:A.indptr[k + 1]], minlength=S * 2).reshape(S, 2) for k in range(len(canon))]
    union = [test["union"][list(test["caps"]).index(cap)].astype(float) for cap in CAPS]
    hit_chars = [np.bincount(cell, weights=u, minlength=S * 2).reshape(S, 2).astype(int).tolist() for u in union]
    dataset = np.array([n.split("/")[0] for n in c["names"]])[c["code"]]
    groups = {"dataset": {d: dataset == d for d in sorted(set(dataset))}, "stratum": {n: c["code"] == k for k, n in enumerate(c["names"])}}
    rng = np.random.default_rng(0)
    ci = {level: text_ci(union, size, {n: tuple(np.flatnonzero(m & (c["label"] == k)) for k in (0, 1)) for n, m in g.items()}, rng) for level, g in groups.items()}
    return {"strata": c["names"], "docs": docs.tolist(), "chars": np.bincount(cell, weights=size, minlength=S * 2).reshape(S, 2).astype(int).tolist(), "caps": CAPS, "hit": hit, "hit_chars": hit_chars, "ci_chars": ci,
            "artifacts": [{"id": ids[canon[k]], "prevalence": round(float(prevalence[k]), 4), "cells": [[int(t), int(per[k][t, 0]), int(per[k][t, 1]), int(per_chars[k][t, 0]), int(per_chars[k][t, 1])] for t in np.flatnonzero(per[k].sum(1))]} for k in range(len(canon))]}


def matrices(ids, jaccard, clusters):
    # for every group of two or more: its members in the order of an average-linkage tree, and their Jaccard overlaps in percent, row by row
    out = {}
    for name, level in clusters["levels"].items():
        labels = np.array(level["labels"])
        for g in sorted(set(labels.tolist())):
            ix = np.flatnonzero(labels == g)
            if len(ix) < 2:
                continue
            sub = jaccard[np.ix_(ix, ix)]
            order = leaves_list(linkage(squareform(1 - sub, checks=False), method="average"))
            out[f"{name}:{g}"] = {"members": [ids[k] for k in ix[order]], "jaccard": np.rint(100 * sub[np.ix_(order, order)]).astype(int).ravel().tolist()}
    return out


def examples(rx, docs, texts, rng):
    # [excerpt, start, end] of the match inside the excerpt, for a seeded draw of the documents the expression matches
    out = []
    for i in rng.sample(docs, k=min(EXAMPLES, len(docs))):
        m = rx.search(texts[i], timeout=1)
        lo = max(0, m.start() - BEFORE)
        out.append([texts[i][lo:m.end() + AFTER], m.start() - lo, m.end() - lo])
    return out


def turns(traces):
    # per (feature, turn): the last attempt's reasoning and reply, how many attempts there were and the message the model was sent
    out = {}
    for t in traces:
        d = out.setdefault((t["id"], t["turn"]), {"attempts": 0, "user": t["user"]})
        d.update(reasoning=t["reasoning"], reply=t["content"], finish=t["finish_reason"], tokens=(t["usage"] or {}).get("completion_tokens"))
        d["attempts"] += 1
    return out


def stage2_shards(plot, rows, traces, validation, jaccard, ids, matches_test_texts):
    # for every point that went through stage 2: the verdict, every round with what the model thought and replied, the validation disagreements (canonical artifacts only) and the closest artifacts
    by_turn, pos = turns(traces), {i: k for k, i in enumerate(ids)}
    out = []
    for key in plot["keys"]:
        r = rows.get(key)
        if r is None:
            out.append(None)
            continue
        best = (r["best"] or {}).get("round") if r["verdict"] == "artifact" else None
        rounds = []
        for x in r["rounds"]:
            p, v, t = x.get("proposal") or {}, x.get("val") or {}, by_turn.get((key, x["round"]), {})
            rounds.append({"round": x["round"], "is_artifact": p.get("is_artifact"), "verdict_reason": p.get("verdict_reason"), "artifact": p.get("artifact"), "description": p.get("description"), "regex": p.get("regex"), "error": x.get("error"),
                           "precision": v.get("precision"), "recall": v.get("recall"), "f1": v.get("f1"), "chosen": x["round"] == best, "feedback": t.get("user") if x["round"] > 1 else None,
                           "reasoning": t.get("reasoning"), "reply": t.get("reply"), "finish": t.get("finish"), "tokens": t.get("tokens"), "attempts": t.get("attempts")})
        near = [[ids[n], round(float(jaccard[pos[key]][n]), 3)] for n in np.argsort(-jaccard[pos[key]])[:NEIGHBOURS + 1] if n != pos[key]][:NEIGHBOURS] if key in pos else []
        out.append({"verdict": r["verdict"], "verdict_reason": r["verdict_reason"], "rounds": rounds, "neighbours": near, "disagreements": disagreements(validation.get(key), matches_test_texts)})
    return out


def disagreements(v, test):
    # documents of a validated artifact on which the judge and the expression differ: matched but judged absent (false positives) and unmatched where the feature fires but judged present (false negatives); [kind, text, start, end, judge reply]
    if not v or "replies" not in v:
        return []
    rx, rng, out = regex.compile(v["regex"]), random.Random(v["row"]), []
    for kind, wanted in (("M", False), ("U", True)):
        wrong = [x for x in v["replies"] if x[0] == kind and x[3] is wanted]
        for _, doc, reply, _ in rng.sample(wrong, k=min(DISAGREE, len(wrong))):
            m = rx.search(test[doc], timeout=1) if kind == "M" else None
            out.append([kind, test[doc], m.start() if m else -1, m.end() if m else -1, reply])
    return out


def quartiles(values):
    return [round(float(v), 3) for v in np.nanpercentile(values, [25, 50, 75])]


def stages(final, validation, clusters, plot, verdict):
    # the numbers of the overview tab: stage 1 (labels of every annotated feature), stage 2 (verdicts), the validation of the canonical artifacts and stage 3 (groups)
    regions1, regions2 = [], []
    for label, m in regions_concentration(plot):
        k, n = int(plot["artifact"][m].sum()), int(m.sum())
        regions1.append({"region": label, "features": n, "artifacts": k, "ci": [round(v, 4) for v in wilson(k, n)]})
        regions2.append({"region": label, "accepted": int((verdict[m] == 1).sum()), "rejected": int((verdict[m] == 2).sum())})
    layers = {int(l): [int((plot["layers"] == l).sum()), int(plot["artifact"][plot["layers"] == l].sum())] for l in sorted(set(plot["layers"].tolist()))}
    scored = [v for v in validation.values() if "f1" in v]
    groups = {name: np.array(list(Counter(v["labels"]).values())) for name, v in clusters["levels"].items()}
    return {"stage1": {"features": len(plot["artifact"]), "artifacts": int(plot["artifact"].sum()), "regions": regions1, "layers": layers},
            "stage2": {"features": len(final), "accepted": int((verdict == 1).sum()), "rejected": int((verdict == 2).sum()), "failed": int((verdict == 3).sum()), "regions": regions2, "rounds": dict(Counter(r["best"]["round"] for r in final.values() if r["verdict"] == "artifact"))},
            "validation": {"artifacts": len(scored), "errors": len(validation) - len(scored), "precision": quartiles([v["precision"] for v in scored]), "recall": quartiles([v["recall"] for v in scored]), "f1": quartiles([v["f1"] for v in scored]),
                           "f1_at_least_08": int(sum(v["f1"] >= 0.8 for v in scored)), "f1_below_05": int(sum(v["f1"] < 0.5 for v in scored)), "judged_per_sample": 50},
            "stage3": {name: {"groups": len(g), "alone": int((g == 1).sum()), "largest": sorted(g.tolist(), reverse=True)[:3], "low_coverage": int(sum(c < 0.8 for c in clusters["levels"][name]["coverage"].values()))} for name, g in groups.items()}}


def main():
    final      = {r["id"]: r for r in json.load(open(f"{FOLDER}/stage2_final.json"))}
    rounds     = {r["id"]: r for r in read("stage2.jsonl")}
    validation = {r["id"]: r for r in read("validation_test.jsonl")}
    clusters   = json.load(open(f"{FOLDER}/stage3_clusters.json"))
    z          = np.load(f"{FOLDER}/stage3_matches.npz")
    ids        = z["ids"].tolist()
    matches    = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    texts, rng = texts_of("val"), random.Random(0)
    inter      = (matches.astype(np.float32) @ matches.astype(np.float32).T).toarray()
    size       = np.asarray(matches.sum(1)).ravel()
    union      = size[:, None] + size[None, :] - inter
    jaccard    = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    canonical  = {ids[c] for c in clusters["levels"]["variant"]["canonical"].values()}
    rows = []
    for k, i in enumerate(ids):
        r, p, v = final[i], final[i]["best"]["proposal"], validation.get(i)
        docs    = matches.indices[matches.indptr[k]:matches.indptr[k + 1]].tolist()
        ok      = v is not None and "f1" in v
        rows.append({"id": i, "layer": r["layer"], "feature": r["feature"], "name": p["artifact"], "description": p["description"], "causes": p["causes"], "strata": p["strata"], "regex": p["regex"], "reason": r["stage1_reason"], "verdict_reason": r["verdict_reason"],
                     "validation": {x: v[x] for x in ("precision", "recall", "f1", "ci", "matched", "unmatched_firing", "judged", "confirmed")} if ok else None, "canonical": i in canonical, "validation_error": v.get("error") if v else None,
                     "n_val_matched": len(docs), "variant": clusters["levels"]["variant"]["labels"][k], "type": clusters["levels"]["type"]["labels"][k], "examples": examples(regex.compile(p["regex"]), docs, texts, rng) if docs else []})
    groups = {name: [{"label": int(g), "canonical": ids[c], "coverage": clusters["levels"][name]["coverage"][g], "members": [ids[k] for k, x in enumerate(clusters["levels"][name]["labels"]) if x == int(g)]} for g, c in clusters["levels"][name]["canonical"].items()] for name in ("variant", "type")}
    plot    = plot_data()
    verdict = np.array([VERDICTS[final[k]["verdict"]] if k in final else 0 for k in plot["keys"]])
    shards("evidence", evidence(plot))
    strata_rows, strata_names = where_it_fires(plot)
    shards("strata", strata_rows)
    shards("stage2", stage2_shards(plot=plot, rows=rounds, traces=read("stage2_traces.jsonl"), validation=validation, jaccard=jaccard, ids=ids, matches_test_texts=texts_of("test")))
    load_split(split="test")
    write(contamination(ids=ids, matches=matches, clusters=clusters, test=np.load(f"{FOLDER}/stage3_test.npz")), "contamination")
    write(matrices(ids=ids, jaccard=jaccard, clusters=clusters), "matrices")
    write(plot["reasons"], "reasons")
    points = {"layer": [l for l, _ in plot["ids"]], "feature": [f for _, f in plot["ids"]], "k_half": plot["k_half"].tolist(), "skew": [round(float(v), 4) for v in plot["y"]], "stage1": plot["artifact"].astype(int).tolist(), "verdict": verdict.tolist(), "threshold": plot["threshold"], "median_k": plot["median_k"]}
    write({"artifacts": rows, "groups": groups, "cuts": {n: clusters["levels"][n]["cut"] for n in ("variant", "type")}}, "artifacts")
    write({"stages": stages(final=final, validation=validation, clusters=clusters, plot=plot, verdict=verdict), "points": points, "strata": strata_names, "shard": SHARD,
           "prompts": {"stage1": open(f"{HERE}/round4/prompt.txt").read(), "stage2": open(f"{FOLDER}/stage2_prompt.txt").read(), "validation": VALIDATION_PROMPT}}, "overview")
    record(output=f"{OUT}/artifacts.json.gz", inputs=[f"{FOLDER}/{n}" for n in ("stage2_final.json", "stage2.jsonl", "stage2_traces.jsonl", "stage3_clusters.json", "stage3_matches.npz", "stage3_test.npz", "validation_test.jsonl", "ann_qwen.json", "items.json")], code=["hackability/export_explorer.py"])
    print(len(rows), "artifacts;", {n: len(g) for n, g in groups.items()}, "groups;", dict(Counter(verdict.tolist())), "verdicts by point")


if __name__ == "__main__":
    main()
