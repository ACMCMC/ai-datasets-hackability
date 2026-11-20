"""Inter-rater reliability of a round: Krippendorff's alpha (nominal, missing answers allowed) with a 95% bootstrap CI over items (2000 resamples). Reads the human exports of this round's items (annotations_<name>_<hash>.json)
and, with --with_llm, ann_qwen.json. Prints alpha among humans and among all raters, the pairwise alphas, the LLM's agreement with itself, and writes alpha.json with the items where the raters disagree and their reasons.
Run: python -m annotations.alpha --name round1"""
import glob
import itertools
import json
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from transformers import HfArgumentParser

from annotations.files import read_json, write_json
from annotations.settings import HERE


BOOTSTRAPS = 2000


# --- Arguments ---
@dataclass
class Arguments:
    name: str      = field(default="round1", metadata={"help": "Round folder inside annotations/"})
    with_llm: bool = field(default=False, metadata={"help": "Also read ann_qwen.json"})


def alpha(units):
    # units: one list of answers per item, missing answers left out
    observed, n = Counter(), 0
    for answers in units:
        m = len(answers)
        if m < 2:
            continue
        n += m
        for a, b in itertools.permutations(range(m), 2):
            observed[(answers[a], answers[b])] += 1 / (m - 1)
    if n < 2:
        return float("nan")

    total = Counter()
    for (a, _), count in observed.items():
        total[a] += count
    disagree = sum(count for (a, b), count in observed.items() if a != b)
    expected = sum(total[a] * total[b] for a, b in itertools.permutations(total, 2)) / (n - 1)
    return float("nan") if expected == 0 else 1 - disagree / expected


def table(raters, ids):
    return [[raters[r][i] for r in raters if raters[r].get(i)] for i in ids]


def with_ci(raters, ids, rng):
    boots  = [alpha(units=table(raters=raters, ids=[ids[j] for j in rng.integers(low=0, high=len(ids), size=len(ids))])) for _ in range(BOOTSTRAPS)]
    low, high = np.nanpercentile(boots, [2.5, 97.5])
    return {"alpha": alpha(units=table(raters=raters, ids=ids)), "ci": [float(low), float(high)]}


def labels_of(file):
    return {i: v["label"] for i, v in file["labels"].items() if v["label"]}


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    folder  = f"{HERE}/{args.name}"
    rng     = np.random.default_rng(0)

    # 1. Load the items and every annotator's labels and reasons
    items = read_json(path=f"{folder}/items.json")
    ids   = [item["id"] for item in items["items"]]
    humans, reasons = {}, {}
    for path in sorted(glob.glob(f"{folder}/annotations_*_{items['hash']}.json")):
        file = read_json(path=path)
        humans[file["annotator"]]  = labels_of(file=file)
        reasons[file["annotator"]] = {i: v["reason"] for i, v in file["labels"].items()}
    llm = {}
    if args.with_llm:
        qwen = read_json(path=f"{folder}/ann_qwen.json")
        llm  = {qwen["annotator"]: labels_of(file=qwen)}
        reasons[qwen["annotator"]] = {i: v["reason"] for i, v in qwen["labels"].items()}
    raters = {**humans, **llm}

    # 2. Alpha overall and pairwise
    pair = lambda a, b: alpha(units=table(raters={"a": a, "b": b}, ids=ids))
    result = {"n_items": len(ids), "humans": list(humans)}
    if len(humans) > 1:
        result["humans_alpha"] = with_ci(raters=humans, ids=ids, rng=rng)
    if llm and humans:
        result["all_alpha"] = with_ci(raters=raters, ids=ids, rng=rng)
    result["human_pairs"]  = {f"{a} / {b}": pair(a=humans[a], b=humans[b]) for a, b in itertools.combinations(humans, 2)}
    result["human_vs_llm"] = {h: pair(a=humans[h], b=next(iter(llm.values()))) for h in humans} if llm else {}
    if llm:
        n_runs = len(next(iter(qwen["labels"].values()))["runs"])
        runs   = {f"run{r}": {i: v["runs"][r] for i, v in qwen["labels"].items()} for r in range(n_runs)}
        result["llm_self_alpha"] = alpha(units=table(raters=runs, ids=ids))

    # 3. The items where the raters disagree, for the debate round
    result["disagreements"] = [
        {"id": i, "answers": {r: raters[r].get(i) for r in raters}, "reasons": {r: reasons[r][i] for r in reasons if reasons[r].get(i)}}
        for i in ids if len({raters[r].get(i) for r in raters if raters[r].get(i)}) > 1
    ]

    # 4. Write and print
    write_json(obj=result, path=f"{folder}/alpha.json", indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "disagreements"}, indent=1), f"\n{len(result['disagreements'])} items with disagreement (see alpha.json)")


if __name__ == "__main__":
    main()
