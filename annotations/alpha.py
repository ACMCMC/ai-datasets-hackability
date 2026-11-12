"""Inter-rater reliability of a round of annotations.build: Krippendorff's alpha (nominal, so missing answers are allowed) with a 95% bootstrap CI over items (2000 resamples).
  python -m annotations.alpha <round>
Reads every annotations_*.json (human exports) and ann_qwen.json in annotations/<round>/ and prints: alpha among humans, among humans and the LLM (each a rater), the mean pairwise alpha between humans and between each human and the LLM,
the LLM's agreement with itself across runs, and the items where the raters disagree, with their reasons (the agenda of the debate). Also written to annotations/<round>/alpha.json."""
import glob
import os
import itertools
import json
import sys
from collections import Counter

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))


def alpha(units):
    """Krippendorff's alpha for nominal data; `units` is a list of lists of answers (one list per item, missing answers left out)."""
    o, n = Counter(), 0
    for u in units:
        m = len(u)
        if m < 2:
            continue
        n += m
        for a, b in itertools.permutations(range(m), 2):
            o[(u[a], u[b])] += 1 / (m - 1)
    if n < 2:
        return float("nan")
    tot = Counter()
    for (a, _), v in o.items():
        tot[a] += v
    do = sum(v for (a, b), v in o.items() if a != b)
    de = sum(tot[a] * tot[b] for a, b in itertools.permutations(tot, 2)) / (n - 1)
    return float("nan") if de == 0 else 1 - do / de


def table(raters, ids):
    return [[raters[r][i] for r in raters if raters[r].get(i)] for i in ids]


def with_ci(raters, ids, rng):
    point = alpha(table(raters, ids))
    boots = [alpha(table(raters, [ids[j] for j in rng.integers(0, len(ids), len(ids))])) for _ in range(2000)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"alpha": point, "ci": [float(lo), float(hi)]}


def main(name):
    d = f"{HERE}/{name}"
    items = json.load(open(f"{d}/items.json"))
    ids = [it["id"] for it in items["items"]]
    humans, notes = {}, {}
    for f in sorted(glob.glob(f"{d}/annotations_*.json")):
        a = json.load(open(f))
        assert a["hash"] == items["hash"], f"{f} was made with other items or another prompt"
        humans[a["annotator"]] = {i: v["label"] for i, v in a["labels"].items() if v.get("label")}
        notes[a["annotator"]] = {i: v.get("reason", "") for i, v in a["labels"].items()}
    llm = {}
    try:
        q = json.load(open(f"{d}/ann_qwen.json"))
        llm = {q["annotator"]: {i: v["label"] for i, v in q["labels"].items() if v["label"]}}
        notes[q["annotator"]] = {i: v["reason"] for i, v in q["labels"].items()}
    except FileNotFoundError:
        pass
    rng = np.random.default_rng(0)
    res = {"n_items": len(ids), "humans": list(humans)}
    if len(humans) > 1:
        res["humans_alpha"] = with_ci(humans, ids, rng)
    if llm and humans:
        res["all_alpha"] = with_ci({**humans, **llm}, ids, rng)
    pair = lambda a, b: alpha(table({"a": a, "b": b}, ids))
    res["human_pairs"] = {f"{a} / {b}": pair(humans[a], humans[b]) for a, b in itertools.combinations(humans, 2)}
    res["human_vs_llm"] = {h: pair(humans[h], next(iter(llm.values()))) for h in humans} if llm else {}
    if llm:
        runs = {f"run{r}": {i: v["runs"][r] for i, v in q["labels"].items() if v["runs"][r]} for r in range(len(next(iter(q["labels"].values()))["runs"]))}
        res["llm_self_alpha"] = alpha(table(runs, ids))
    allr = {**humans, **llm}
    res["disagreements"] = [{"id": i, "answers": {r: allr[r].get(i) for r in allr}, "reasons": {r: notes[r][i] for r in notes if notes[r].get(i)}}
                            for i in ids if len({allr[r].get(i) for r in allr if allr[r].get(i)}) > 1]
    json.dump(res, open(f"{d}/alpha.json", "w"), indent=1)
    show = {k: v for k, v in res.items() if k != "disagreements"}
    print(json.dumps(show, indent=1), f"\n{len(res['disagreements'])} items with disagreement (see alpha.json)")


if __name__ == "__main__":
    main(sys.argv[1])
