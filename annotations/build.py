"""Builds one round of the human annotation study of the artifact tags (inter-rater reliability, Krippendorff's alpha).
  python -m annotations.build [round_name] [n_items]
Draws n items (default 50) by seeded stratified random sampling, with no LLM and no hand choice. Population: every described DetectorScope feature with 5 human and 5 AI snippets. Two strata, split by the project's own
numeric artifact tests (config.yaml `contamination`, hackability.ds_artifacts): "gates" = pass on val and replicate on test, "rest" = everything else. Equal allocation, n/2 simple random draws from each (seed 0). The strata
are not labels, we do not know which features are artifacts; "gates" holds the features likely to be artifacts and "rest" the ones that are likely not, and is mostly ordinary features. Each item's inclusion probability is saved
in key.json so that any estimate can be reweighted to the whole population. Order: random within each stratum, strata alternating, so any prefix (for example the first 25) is balanced. The same file serves humans and the LLM: annotations/<round>/items.json holds the prompt template (PROMPT, word for word) and the 50 items (description, 5 human and 5 AI snippets, fixed order, no dataset names);
annotations/<round>/annotate_<round>.html (standalone, data embedded) is what annotators get; `key.json` maps item ids to features and Qwen's earlier tag (never shown to annotators). To refine the prompt, edit PROMPT and rebuild into a new round."""
import hashlib
import itertools
import os
import json
import random
import sys

from hackability.data import CFG

W = CFG["work_dir"]
HERE = os.path.dirname(os.path.abspath(__file__))
E = f"{W}/detectorscope/export"
SEED = 0

PROMPT = """# Task
You will be shown a description of a feature present on a dataset of texts that are either written by AI or a human.
However, some of those features are not real authorship features, i.e., features present in the text because the writer is AI or human, but rather because the dataset has been generated following a specific procedure (which we call an artifact).

Your job is to inspect the description of the feature and consider the 5 human examples and AI examples shown below to determine whether the feature is a dataset generation artifact or not. In the examples, the span that you have to pay attention to is present in between double angle brackets '<<' and '>>'.

Description: [DESCRIPTION]

Human example 1:
```
[EXAMPLE 1]
```

Human example 2:
```
[EXAMPLE 2]
```

Human example 3:
```
[EXAMPLE 3]
```

Human example 4:
```
[EXAMPLE 4]
```

Human example 5:
```
[EXAMPLE 5]
```

AI example 1:
```
[EXAMPLE 1]
```

AI example 2:
```
[EXAMPLE 2]
```

AI example 3:
```
[EXAMPLE 3]
```

AI example 4:
```
[EXAMPLE 4]
```

AI example 5:
```
[EXAMPLE 5]
```"""

# Not part of the prompt the annotators read: the answer format the LLM is told in its system message (humans click one of the two buttons).
LABELS = {"artifact": "Artifact", "not_artifact": "Not an artifact"}


def render(template, item):
    """The full prompt of one item, as the LLM receives it (the page builds the same text)."""
    out = template.replace("[DESCRIPTION]", item["description"])
    for who, key in (("Human", "human"), ("AI", "ai")):
        for i, ex in enumerate(item[key], 1):
            out = out.replace(f"{who} example {i}:\n```\n[EXAMPLE {i}]", f"{who} example {i}:\n```\n{ex}", 1)
    return out


def build(name="round1", n=50):

    feats = json.load(open(f"{E}/ds_features.json"))
    tags = json.load(open(f"{E}/ds_tags.json"))["tag"]
    gate = json.load(open(f"{E}/ds_artifact.json"))
    rng = random.Random(SEED)
    pool = {"gates": [], "rest": []}
    for k, line in enumerate(open(f"{E}/ds_examples.jsonl")):
        r = json.loads(line)
        h, a = [x for x in r["inside"] + r["outside"] if x["label"] == "human"], [x for x in r["inside"] + r["outside"] if x["label"] == "AI"]
        if len(h) == 5 and len(a) == 5 and feats["terse"][k].strip():
            pool["gates" if gate["passes"][k] and gate["replicates"][k] else "rest"].append((k, r, h, a))
    drawn = {}
    for t, size in zip(pool, (n - n // 2, n // 2)):
        drawn[t] = [(*c, t, size / len(pool[t])) for c in rng.sample(pool[t], size)]  # the last element is the inclusion probability
    chosen = [c for pair in itertools.zip_longest(*drawn.values()) for c in pair if c]  # alternating, random order within each stratum
    clean = lambda x: x["text"].replace("\\n", "\n")  # snippets are stored on one line with \n escaped
    items, key = [], {}
    for i, (k, r, h, a, t, pr) in enumerate(chosen, 1):
        rng.shuffle(h), rng.shuffle(a)  # inside and outside snippets mixed, so the position says nothing
        iid = f"i{i:02d}"
        items.append({"id": iid, "description": feats["terse"][k].strip(), "human": [clean(x) for x in h], "ai": [clean(x) for x in a]})
        key[iid] = {"row": r["row"], "layer": r["layer"], "feature": r["feature"], "qwen_tag": tags[k], "skew_val": gate["skew_val"][k], "stratum_sampled": t, "inclusion_prob": pr, "stratum": r["stratum"]}
    data = {"prompt": PROMPT, "labels": LABELS, "items": items}
    data["hash"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:10]
    out = f"{HERE}/{name}"
    os.makedirs(out, exist_ok=True)
    json.dump(data, open(f"{out}/items.json", "w"), ensure_ascii=False, indent=1)
    json.dump(key, open(f"{out}/key.json", "w"), indent=1)
    page = open(os.path.join(os.path.dirname(__file__), "annotate.html")).read().replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    open(f"{out}/annotate_{name}.html", "w").write(page)
    print(f"{out}: {len(items)} items, hash {data['hash']}", {t: sum(v["stratum_sampled"] == t for v in key.values()) for t in pool})


if __name__ == "__main__":
    build(*(sys.argv[1:2] or ["round1"]), *(int(v) for v in sys.argv[2:3]))
