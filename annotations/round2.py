"""Round 2: 10 human and 10 AI snippets per feature (165 characters of context, every active token marked) with activation, dataset and skew, plus the generation process of each dataset shown.
Population: features that separate the classes inside their dominant stratum (config.yaml contamination: min_fire, min_skew) and have 10 snippets per class; 50 drawn at random from two strata (numeric tests pass and replicate, or not).
The snippets go to the work directory (ds_examples_round2.jsonl), the generation processes come from annotations/dataset_generation.json.
Run: python -m annotations.round2 --step snippets (ds-venv, CPU), then python -m annotations.round2 --step build"""
import json
import random
from dataclasses import dataclass, field

from transformers import HfArgumentParser

from annotations.files import read_json, read_text
from annotations.output import write_round
from annotations.render import half_up, render_datasets
from annotations.sampling import alternate, stratified_draw
from annotations.settings import EXPORT, HERE, LABELS, SEED
from annotations.snippets import PER_SIDE, candidates, dataset_processes, pick
from hackability.ds_tag import examples


FOLDER   = f"{HERE}/round2"
SNIPPETS = f"{EXPORT}/ds_examples_round2.jsonl"
CTX      = 165
QUESTION = "Is this feature a dataset generation artifact?"


# --- Arguments ---
@dataclass
class Arguments:
    step: str    = field(default="build", metadata={"help": "snippets: write the snippets of the candidate features, build: draw the items and write the round"})
    n_items: int = field(default=50, metadata={"help": "Features to annotate"})


def build_item(i, record, picked, processes, prompt):
    examples_of = {
        key: [{"text": x["text"].replace("\\n", "\n"), "act": x["act"], "dataset": processes[x["dset"]]["name"], "skew": half_up(value=record["dataset_skew"][x["dset"]])} for x in picked[label]]
        for key, label in (("human", "human"), ("ai", "AI"))
    }
    codes = sorted({x["dset"] for x in picked["human"] + picked["AI"]}, key=lambda code: processes[code]["name"])
    item  = {"id": f"i{i:02d}", "processes": [processes[c] for c in codes], **examples_of}
    item["prompt_text"] = render_datasets(template=prompt, item=item)
    return item


def snippets():
    _, rows = candidates()
    print(len(rows), "candidate features", flush=True)
    examples(rows=rows, ctx=CTX, n_in=PER_SIDE, n_out=PER_SIDE, out=SNIPPETS, extra=True, multi=True)


def build(n_items):
    rng = random.Random(SEED)

    # 1. Load the numeric test results, the old tags, the dataset descriptions and the prompt
    gate      = read_json(path=f"{EXPORT}/ds_artifact.json")
    tags      = read_json(path=f"{EXPORT}/ds_tags.json")["tag"]
    processes = dataset_processes(path=f"{HERE}/dataset_generation.json")
    prompt    = read_text(path=f"{FOLDER}/prompt.txt").rstrip("\n")

    # 2. Pool the candidate features that have 10 snippets per class, by stratum
    pools = {"gates": [], "rest": []}
    for line in open(SNIPPETS):
        record = json.loads(line)
        picked = pick(record=record, rng=random.Random(SEED + record["row"]))
        if picked:
            stratum = "gates" if gate["passes"][record["row"]] and gate["replicates"][record["row"]] else "rest"
            pools[stratum].append((record, picked))

    # 3. Draw each stratum at random and alternate them
    chosen = alternate(drawn=stratified_draw(pools=pools, n=n_items, rng=rng))

    # 4. Build the items and the key that links them back to the features
    items, key = [], {}
    for i, (record, picked, stratum, prob) in enumerate(chosen, 1):
        item = build_item(i=i, record=record, picked=picked, processes=processes, prompt=prompt)
        items.append(item)
        key[item["id"]] = {
            "row": record["row"], "layer": record["layer"], "feature": record["feature"], "stratum": record["stratum"], "stratum_sampled": stratum, "inclusion_prob": prob,
            "skew_val": gate["skew_val"][record["row"]], "qwen_tag": tags[record["row"]],
        }

    # 5. Write the round
    data = {"prompt": prompt, "intro": prompt.split("Dataset names and generation processes:")[0].strip(), "question": QUESTION, "labels": LABELS, "items": items}
    digest = write_round(name="round2", data=data, key=key)
    print(f"round2: {len(items)} items, hash {digest}, population { {s: len(p) for s, p in pools.items()} }")


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    {"snippets": snippets, "build": lambda: build(n_items=args.n_items)}[args.step]()


if __name__ == "__main__":
    main()
