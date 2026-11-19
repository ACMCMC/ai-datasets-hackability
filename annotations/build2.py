"""Round 2 of the human annotation study of the artifact tags. Two steps:
  python -m annotations.build2 snippets          (ds-venv, CPU) the snippets of every candidate feature, to annotations/round2/examples.jsonl
  python -m annotations.build2 build [n_items]   (main venv) the sample, the prompt of each item, items.json, key.json and annotate_round2.html
Differences from round 1 (annotations.build): the feature description is not shown; each item has 10 human and 10 AI snippets of 1.5x the context (165 characters each side) with their activation strength, dataset name and the
feature's skew in that dataset; the generation process of every dataset shown is part of the prompt (annotations/round2/dataset_generation.json); and the population only holds features that separate AI from human at all.
Sampling (seeded, no LLM, no hand choice): population = features that fire in at least min_fire val documents of their dominant stratum with an absolute skew of at least min_skew there (config.yaml `contamination`) and that have
10 snippets per class; two strata, "gates" = also not carried over to other datasets and replicated on test (hackability.ds_artifacts), "rest" = the others; n/2 simple random draws from each (seed 0); each item's inclusion
probability is saved in key.json; order random within each stratum, strata alternating. The strata are not labels, we do not know which features are artifacts.
Every active token inside a snippet's window is marked with << >> (touching tokens as one span); the activation strength is the maximum over the document, which is the strongest token, always inside the window.
Snippets of a feature: the 5 strongest in its dominant stratum and the 5 strongest in other datasets and domain families per class, a shortfall of one filled from the other, then shuffled. Skew in a dataset: AI share among the
val documents where the feature fires in that dataset minus the AI share of the dataset's val documents (positive: leans AI). `prompt_text` of each item is the exact text the LLM receives."""
import hashlib
import itertools
import json
import os
import random
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

from hackability.data import CFG

W = CFG["work_dir"]
E = f"{W}/detectorscope/export"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/round2"
CTX, PER_SIDE, N_IN, SEED = 165, 10, 5, 0
DATASETS = {"outfox": ("OUTFOX", "OUTFOX"), "detectrl": ("DetectRL", "DetectRL"), "ghostbuster": ("Ghostbuster", "Ghostbuster"), "m4": ("M4", "M4"), "hc3": ("HC3", "HC3 ("),
            "gpt2output": ("GPT-2 Output Dataset", "GPT-2"), "mage": ("MAGE", "MAGE"), "coling_m4gt": ("COLING 2025 M4GT", "COLING 2025"), "raid": ("RAID", "RAID"),
            "turingbench": ("TuringBench", "TuringBench"), "mgtbench": ("MGTBench", "MGTBench"), "pan24": ("PAN 2024", "PAN 2024"), "cheat": ("CHEAT", "CHEAT"),
            "gpabenchmark": ("GPABenchmark", "GPABenchmark"), "beemo": ("Beemo", "Beemo"), "seqxgpt": ("SeqXGPT-Bench", "SeqXGPT"), "hart": ("HART", "HART"),
            "hc3plus": ("HC3 Plus", "HC3 Plus")}
LABELS = {"artifact": "Artifact", "not_artifact": "Not an artifact"}
QUESTION = "Is this feature a dataset generation artifact?"

HEAD = r"""# Task
You will be shown a set of examples of a feature present on a dataset of texts that are either written by AI or a human.
This feature was identified by a sparse autoencoder, which is a model that has learned to identify shared patterns in text.
Some of the features might be features that can be indicators of whether a text is AI or human, but among those, some might be "generation artifacts".

A generation artifact is defined as a feature that is conditionally dependent on the generation process of a dataset, i.e., for a feature $f$.
If the presence of such feature in a text depends on what was the pipeline used to generate that dataset (e.g. web scraping, summarize-then-write, OCR...).

Your job is to inspect the feature and consider the 10 human examples and AI examples shown below to determine whether the feature is a dataset generation artifact or not. In the examples, the span that you have to pay attention to is present in between double angle brackets '<<' and '>>'.

Rules:
- If no trend or commonality can be identified in the spans, then there is no feature, so it's not an artifact.
- Consider the activation strength when making a decision. Stronger activations for a shared pattern might outweigh unrelated, minimal activations that could be spurious feature activations.
- These texts might come from the same or different datasets. You might consider the information on the generation of each dataset to help determine whether some feature could be an artifact.
- The skew of a feature in a dataset is defined as $\mathrm{skew} = P(\mathrm{AI} \mid \mathrm{feature},\ \mathrm{dataset}) - P(\mathrm{AI} \mid \mathrm{dataset})$

"""
PROCESSES = "Dataset names and generation processes: [{[NAME] : [PROCESS]}]\n\n"
HEADER = "{who} example {i} (activation strength=XX.XX, dataset=Dataset_name_{i}, skew in the dataset=XX.XX):\n```\n[EXAMPLE {i}]\n```"
PROMPT = HEAD + PROCESSES + "\n\n".join(HEADER.format(who=w, i=i) for w in ("Human", "AI") for i in range(1, PER_SIDE + 1))


def half_up(v):
    """Two decimals, halves rounded up: the page (JavaScript) and the prompt text (Python) then print the same number."""
    return float(Decimal(str(v)).quantize(Decimal("0.01"), ROUND_HALF_UP)) + 0.0


def render(prompt, item):
    """The prompt of one item exactly as the LLM receives it: the datasets shown with their generation process, then the 10 + 10 examples with their values."""
    procs = "[" + ",\n".join("{" + f"{p['name']} : {p['process']}" + "}" for p in item["processes"]) + "]"
    out = prompt.replace("[{[NAME] : [PROCESS]}]", procs)
    for who, key in (("Human", "human"), ("AI", "ai")):
        for i, ex in enumerate(item[key], 1):
            old = HEADER.format(who=who, i=i)
            assert old in out
            out = out.replace(old, f"{who} example {i} (activation strength={ex['act']:.2f}, dataset={ex['dataset']}, skew in the dataset={ex['skew']:.2f}):\n```\n{ex['text']}\n```", 1)
    return out


def candidates():
    g = json.load(open(f"{E}/ds_artifact.json"))
    K = CFG["contamination"]
    return g, {k for k in range(len(g["n_val"])) if g["n_val"][k] >= K["min_fire"] and abs(g["skew_val"][k]) >= K["min_skew"]}


def snippets():
    from hackability.ds_tag import examples
    os.makedirs(OUT, exist_ok=True)
    _, rows = candidates()
    print(len(rows), "candidate features", flush=True)
    examples(rows=rows, ctx=CTX, n_in=PER_SIDE, n_out=PER_SIDE, out=f"{OUT}/examples.jsonl", extra=True, multi=True)


def pick(rec, rng):
    """10 snippets of each class (5 inside and 5 outside, a shortfall filled from the other side), shuffled; None when a class has fewer than 10."""
    out = {}
    for lab in ("human", "AI"):
        inside = [x for x in rec["inside"] if x["label"] == lab]
        outside = [x for x in rec["outside"] if x["label"] == lab]
        a, b = inside[:N_IN], outside[:PER_SIDE - N_IN]
        a += inside[N_IN:][:PER_SIDE - len(a) - len(b)]
        b += outside[PER_SIDE - N_IN:][:PER_SIDE - len(a) - len(b)]
        chosen = a + b
        if len(chosen) < PER_SIDE:
            return None
        rng.shuffle(chosen)
        out[lab] = chosen
    return out


def build(n=50):
    gen = {x["dataset_name"]: x["generation_process"] for x in json.load(open(f"{OUT}/dataset_generation.json"))}
    process = {}
    for code, (name, start) in DATASETS.items():
        (full,) = [k for k in gen if k.startswith(start)]
        process[code] = {"name": name, "process": gen[full]}
    g, rows = candidates()
    tags = json.load(open(f"{E}/ds_tags.json"))["tag"]
    rng = random.Random(SEED)
    pool = {"gates": [], "rest": []}
    for k, line in enumerate(open(f"{OUT}/examples.jsonl")):
        rec = json.loads(line)
        if rec["row"] not in rows:
            continue
        sel = pick(rec, random.Random(SEED + rec["row"]))
        if sel:
            pool["gates" if g["passes"][rec["row"]] and g["replicates"][rec["row"]] else "rest"].append((rec, sel))
    drawn = {}
    for t, size in zip(pool, (n - n // 2, n // 2)):
        drawn[t] = [(*c, t, size / len(pool[t])) for c in rng.sample(pool[t], size)]
    chosen = [c for pair in itertools.zip_longest(*drawn.values()) for c in pair if c]
    items, key = [], {}
    for i, (rec, sel, t, pr) in enumerate(chosen, 1):
        ex = {w: [{"text": x["text"].replace("\\n", "\n"), "act": x["act"], "dataset": process[x["dset"]]["name"], "skew": half_up(rec["dataset_skew"][x["dset"]])} for x in sel[lab]] for w, lab in (("human", "human"), ("ai", "AI"))}
        codes = sorted({x["dset"] for w in ("inside", "outside") for x in rec[w] if x in sel["human"] + sel["AI"]}, key=lambda c: process[c]["name"])
        item = {"id": f"i{i:02d}", "processes": [process[c] for c in codes], **ex}
        item["prompt_text"] = render(PROMPT, item)
        items.append(item)
        key[item["id"]] = {"row": rec["row"], "layer": rec["layer"], "feature": rec["feature"], "stratum": rec["stratum"], "stratum_sampled": t, "inclusion_prob": pr,
                           "skew_val": g["skew_val"][rec["row"]], "qwen_tag": tags[rec["row"]]}
    data = {"prompt": PROMPT, "intro": PROMPT.split("Dataset names and generation processes:")[0].strip(), "question": QUESTION, "labels": LABELS, "items": items}
    data["hash"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:10]
    json.dump(data, open(f"{OUT}/items.json", "w"), ensure_ascii=False, indent=1)
    json.dump(key, open(f"{OUT}/key.json", "w"), indent=1)
    page = open(f"{HERE}/annotate.html").read().replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    open(f"{OUT}/annotate_round2.html", "w").write(page)
    print(f"{OUT}: {len(items)} items, hash {data['hash']}, population", {t: len(v) for t, v in pool.items()})


if __name__ == "__main__":
    {"snippets": snippets, "build": lambda: build(*(int(v) for v in sys.argv[2:3]))}[sys.argv[1]]()
