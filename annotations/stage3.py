"""Stage 3 of the annotation study: how many different artifacts are there? Its result is the canonical artifacts. Many of the 1,137 stage 2 artifacts describe the same thing, so they are grouped by what their regular expressions match on the val documents.
 --step match: runs every chosen regular expression on all val documents; saves the (artifacts x documents) match matrix and, per artifact, the strings it matches (round4/all/stage3_matches.npz and stage3_strings.json).
 --step cluster: the similarity of two artifacts is the Jaccard overlap of the documents they match. Greedy rule at each level (variants, types): rank the artifacts by how many others have similarity >= the level's cut (ties: the higher val F1 of stage 2), take the first as the canonical artifact of a group made of it and every artifact not yet grouped with similarity >= the cut to it, remove the group, repeat. Every member is within the cut of its canonical artifact. Gives round4/all/stage3_clusters.json and a printed summary; chosen without any judge and without the test split; `coverage` is the share of the documents that any member matches which the canonical one matches.
 --step test: runs the canonical artifacts on the TEST documents (matches, matched characters, and the characters matched by the artifacts that pass each cap, the cap being decided on val prevalence); the contamination we report comes from it (round4/all/stage3_test.npz).
 --step spans: for the canonical artifacts, the characters of each val document that their expressions match (every match, overlaps counted once), saved in round4/all/stage3_spans.npz: per artifact and document, and per document for the artifacts that match at most each share `caps` of the val documents (the contamination by text).
Run: python -m annotations.stage3 --step match, then --step cluster, then --step spans (val) and --step test (the contamination of the test documents). Needs no GPU."""
import json
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np
import regex
import scipy.sparse as sp
from transformers import HfArgumentParser

from annotations.extract import CORPUS, FOLDER, finished, load_split
from annotations.fresh import record


@dataclass
class Arguments:
    step: str      = field(default="match", metadata={"help": "match: run the regular expressions on val, cluster: group the artifacts, spans: characters matched by the canonical artifacts on val, test: the canonical artifacts on the test documents"})
    workers: int   = field(default=64, metadata={"help": "Processes that run the regular expressions"})
    levels: str    = field(default="0.8,0.5", metadata={"help": "Minimum Jaccard overlap of a variant and of a type with its canonical artifact"})
    strings: int   = field(default=300, metadata={"help": "Matched strings kept per artifact"})
    caps: str      = field(default="0.01,0.05,0.2,1.0", metadata={"help": "spans: the contamination counts the artifacts that match at most this share of the val documents (one count per cap)"})


def match_chunk(task):
    # the documents lo to hi that the pattern matches, and what it matched in each; invalid patterns and timeouts raise
    pattern, lo, hi, split = task
    rx    = regex.compile(pattern)
    found = [rx.search(text, timeout=1) for text in CORPUS[split]["text"][lo:hi]]
    return [lo + i for i, m in enumerate(found) if m], [m.group(0)[:60] for m in found if m]


def run_all(pool, rows, split="val", size=4000, keep=300):
    n, cols, strings = len(CORPUS[split]["text"]), [], {}
    for k, row in enumerate(rows):
        try:
            parts = pool.map(match_chunk, [(row["best"]["proposal"]["regex"], lo, min(lo + size, n), split) for lo in range(0, n, size)])
        except Exception as e:
            print(row["id"], type(e).__name__, flush=True)
            parts = []
        docs = [d for p in parts for d in p[0]]
        cols.append(docs)
        strings[row["id"]] = [s for p in parts for s in p[1]][:keep]
        if k % 100 == 0:
            print(k, len(rows), flush=True)
    return sp.csr_matrix((np.ones(sum(map(len, cols)), dtype=bool), np.concatenate(cols).astype(int), np.cumsum([0] + [len(c) for c in cols])), shape=(len(rows), n)), strings


def covered(spans):
    # characters inside the union of the (start, end) spans
    total, end = 0, 0
    for a, b in sorted(spans):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def span_chunk(task):
    # per document lo to hi: the characters each pattern matches, and the characters matched by the patterns of every group of `groups`; a pattern that times out on a document counts as no match there
    patterns, groups, lo, hi, split = task
    rxs, per, union = [regex.compile(p) for p in patterns], [], []
    for text in CORPUS[split]["text"][lo:hi]:
        spans = []
        for rx in rxs:
            try:
                spans.append([m.span() for m in rx.finditer(text, timeout=1) if m.end() > m.start()])
            except TimeoutError:
                spans.append([])
        per.append([covered(s) for s in spans])
        union.append([covered([x for k in g for x in spans[k]]) for g in groups])
    return np.array(per, dtype=np.int32).reshape(-1, len(patterns)), np.array(union, dtype=np.int32).reshape(-1, len(groups))


def spans(args, pool):
    clusters = json.load(open(f"{FOLDER}/stage3_clusters.json"))
    canon = sorted(clusters["levels"]["variant"]["canonical"].values())
    z = np.load(f"{FOLDER}/stage3_matches.npz")
    M = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))[canon].tocsr()
    n, caps = M.shape[1], [float(c) for c in args.caps.split(",")]
    prevalence = np.diff(M.indptr) / n
    groups = [np.flatnonzero((prevalence > 0) & (prevalence <= cap)).tolist() for cap in caps]  # an expression that matched nothing on val (the one that timed out) is left out
    rows = {r["id"]: r for r in finished()}
    patterns = [rows[z["ids"][k]]["best"]["proposal"]["regex"] for k in canon]
    size = 500
    parts = pool.map(span_chunk, [(patterns, groups, lo, min(lo + size, n), "val") for lo in range(0, n, size)])
    per, union = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    chars = sp.csr_matrix(per.T)
    np.savez_compressed(f"{FOLDER}/stage3_spans.npz", ids=z["ids"][canon], caps=np.array(caps), data=chars.data, indices=chars.indices, indptr=chars.indptr, shape=np.array(chars.shape), union=union.T)
    record(output=f"{FOLDER}/stage3_spans.npz", inputs=[f"{FOLDER}/stage3_matches.npz", f"{FOLDER}/stage3_clusters.json", f"{FOLDER}/stage2.jsonl"], code=["annotations/stage3.py", "annotations/extract.py"])


def on_test(args, pool):
    # the contamination of the TEST documents: the canonical artifacts run on test; which artifacts count (prevalence up to each cap) is decided on val, as in `spans`
    clusters = json.load(open(f"{FOLDER}/stage3_clusters.json"))
    canon = sorted(clusters["levels"]["variant"]["canonical"].values())
    z = np.load(f"{FOLDER}/stage3_matches.npz")
    M = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))[canon].tocsr()
    caps, prevalence = [float(c) for c in args.caps.split(",")], np.diff(M.indptr) / M.shape[1]
    groups = [np.flatnonzero((prevalence > 0) & (prevalence <= cap)).tolist() for cap in caps]
    rows = {r["id"]: r for r in finished()}
    chosen = [{"id": z["ids"][k], "best": rows[z["ids"][k]]["best"]} for k in canon]
    n = len(CORPUS["test"]["text"])
    hit, _ = run_all(pool=pool, rows=chosen, split="test", keep=0)
    parts = pool.map(span_chunk, [([c["best"]["proposal"]["regex"] for c in chosen], groups, lo, min(lo + 500, n), "test") for lo in range(0, n, 500)])
    per, union = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    chars = sp.csr_matrix(per.T)
    np.savez_compressed(f"{FOLDER}/stage3_test.npz", ids=z["ids"][canon], caps=np.array(caps), match_data=hit.data, match_indices=hit.indices, match_indptr=hit.indptr, shape=np.array(hit.shape),
                        data=chars.data, indices=chars.indices, indptr=chars.indptr, union=union.T)
    record(output=f"{FOLDER}/stage3_test.npz", inputs=[f"{FOLDER}/stage3_matches.npz", f"{FOLDER}/stage3_clusters.json", f"{FOLDER}/stage2.jsonl"], code=["annotations/stage3.py", "annotations/extract.py"])


def quality(ids):
    # tie-break between members that overlap equally with the rest: the val F1 of stage 2 (a val quantity, never test)
    rows = {r["id"]: r for r in finished()}
    return np.array([rows[i]["best"]["val"]["f1"] for i in ids])


def greedy(jaccard, cut, quality):
    # groups and their canonical artifacts: most near-duplicates first (ties: quality), each canonical artifact takes the ungrouped artifacts within `cut` of it
    near, labels, canon = jaccard >= cut, np.full(len(jaccard), -1), {}
    for k in sorted(range(len(jaccard)), key=lambda k: (-near[k].sum(), -quality[k])):
        if labels[k] < 0:
            labels[near[k] & (labels < 0)] = len(canon)
            canon[len(canon)] = k
    return labels, canon


def cluster(args):
    z       = np.load(f"{FOLDER}/stage3_matches.npz")
    ids     = z["ids"].tolist()
    m       = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])).astype(np.float32)
    inter   = (m @ m.T).toarray()
    size    = np.asarray(m.sum(1)).ravel()
    union   = size[:, None] + size[None, :] - inter
    jaccard = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    np.fill_diagonal(jaccard, 1)
    rows    = {r["id"]: r for r in finished()}
    kappa   = quality(ids=ids)
    out     = {"ids": ids, "levels": {}}
    for name, cut in zip(("variant", "type"), map(float, args.levels.split(","))):
        labels, canon = greedy(jaccard=jaccard, cut=cut, quality=kappa)
        coverage = {}
        for g, k in canon.items():
            union = np.asarray(m[np.flatnonzero(labels == g)].sum(0)).ravel() > 0
            coverage[g] = float(m[k].toarray().ravel()[union].mean()) if union.any() else 0.0
        out["levels"][name] = {"cut": cut, "labels": labels.tolist(), "canonical": canon, "coverage": coverage}
        sizes  = Counter(labels.tolist())
        print(f"{name} (Jaccard >= {cut}): {len(sizes)} groups from {len(ids)} artifacts; {sum(v == 1 for v in sizes.values())} alone; largest {sizes.most_common(3)}", flush=True)
    top = np.sort(jaccard - np.eye(len(ids)), axis=1)[:, -1]
    print("nearest-neighbour Jaccard quartiles:", np.round(np.percentile(top, [25, 50, 75]), 2).tolist(), "; artifacts matching nothing:", int((size == 0).sum()))
    out["names"] = {i: rows[i]["best"]["proposal"]["artifact"] for i in ids}
    json.dump(out, open(f"{FOLDER}/stage3_clusters.json", "w"), ensure_ascii=False)
    record(output=f"{FOLDER}/stage3_clusters.json", inputs=[f"{FOLDER}/stage3_matches.npz", f"{FOLDER}/stage2.jsonl"], code=["annotations/stage3.py"])


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    if args.step == "cluster":
        return cluster(args)
    load_split(split="val")
    if args.step == "test":
        load_split(split="test")
        return on_test(args=args, pool=Pool(args.workers))
    if args.step == "spans":
        return spans(args=args, pool=Pool(args.workers))
    rows = [r for r in finished() if r["verdict"] == "artifact" and r["best"]]
    pool = Pool(args.workers)
    m, strings = run_all(pool=pool, rows=rows, keep=args.strings)
    np.savez_compressed(f"{FOLDER}/stage3_matches.npz", ids=np.array([r["id"] for r in rows]), data=m.data, indices=m.indices, indptr=m.indptr, shape=np.array(m.shape))
    json.dump(strings, open(f"{FOLDER}/stage3_strings.json", "w"), ensure_ascii=False)
    record(output=f"{FOLDER}/stage3_matches.npz", inputs=[f"{FOLDER}/stage2_final.json", f"{FOLDER}/stage2.jsonl"], code=["annotations/stage3.py", "annotations/extract.py"])


if __name__ == "__main__":
    main()
