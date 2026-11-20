"""Round 3: 10 human and 10 AI snippets per feature, each the 20 tokens on each side of the strongest token with every active token marked. The activation strength is the feature's activation normalized to mean 0 and std 1
(over the strongest activation of the feature in each val document where it is active), each example shows its dataset/domain with the skew in the stratum (AI share among the firing documents of the stratum minus the AI share of the
stratum) and the stratum share (share of the firing documents that belong to the stratum), both in percent, and the one-paragraph generation process of each dataset shown (round3/dataset_generation_oneline.json).
An independent resample of round 2 (seed 1, round 2 used 0): candidate features with 10 snippets per class, 50 drawn at random from two strata (numeric tests pass and replicate, or not), and the snippets of each feature drawn at random among its firing documents (5 inside its dominant stratum and 5 outside per class), not the strongest ones. items.json holds no prompt, annotations.llm renders it from prompt.txt.
Run: python -m annotations.round3 --step snippets (ds-venv, CPU), then python -m annotations.round3 --step build"""
import json
import random
from dataclasses import dataclass, field

from transformers import HfArgumentParser

from annotations.files import read_json, read_text
from annotations.output import write_round
from annotations.render import half_up
from annotations.sampling import alternate, stratified_draw
from annotations.settings import EXPORT, HERE, LABELS
from annotations.snippets import PER_SIDE, candidates, dataset_processes, pick
from hackability.ds_tag import examples


FOLDER   = f"{HERE}/round3"
SNIPPETS = f"{EXPORT}/ds_examples_round3.jsonl"
WINDOW   = 20
QUESTION = "Is this feature a dataset generation artifact?"


# --- Arguments ---
@dataclass
class Arguments:
    step: str    = field(default="build", metadata={"help": "snippets: write the snippets of the candidate features, build: draw the items and write the round"})
    n_items: int = field(default=50, metadata={"help": "Features to annotate"})
    seed: int    = field(default=1, metadata={"help": "Seed of the draw of features and snippets (round 2 used 0)"})


def build_example(x, record, processes):
    skew, share = record["stratum_stats"][x["dataset"]]
    return {
        "text"         : x["text"].replace("\\n", "\n"),
        "act_z"        : half_up(value=(x["act"] - record["act_mean"]) / record["act_std"]),
        "dataset"      : processes[x["dset"]]["name"],
        "domain"       : x["dataset"].split("/", 1)[1],
        "stratum_skew" : half_up(value=100 * skew, places=1),
        "stratum_share": half_up(value=100 * share, places=1),
    }


def build_item(i, record, picked, processes):
    examples_of = {key: [build_example(x=x, record=record, processes=processes) for x in picked[label]] for key, label in (("human", "human"), ("ai", "AI"))}
    codes = sorted({x["dset"] for x in picked["human"] + picked["AI"]}, key=lambda code: processes[code]["name"])
    return {"id": f"i{i:02d}", "processes": [processes[c] for c in codes], **examples_of}


def snippets(seed):
    _, rows = candidates()
    print(len(rows), "candidate features", flush=True)
    examples(rows=rows, n_in=PER_SIDE, n_out=PER_SIDE, out=SNIPPETS, extra=True, multi=True, window_tokens=WINDOW, random_state=seed)


def build(n_items, seed):
    rng = random.Random(seed)

    # 1. Load the numeric test results, the old tags, the dataset descriptions and the prompt
    gate      = read_json(path=f"{EXPORT}/ds_artifact.json")
    tags      = read_json(path=f"{EXPORT}/ds_tags.json")["tag"]
    processes = dataset_processes(path=f"{FOLDER}/dataset_generation_oneline.json")
    prompt    = read_text(path=f"{FOLDER}/prompt.txt").rstrip("\n")

    # 2. Pool the candidate features that have 10 snippets per class, by stratum
    pools = {"gates": [], "rest": []}
    for line in open(SNIPPETS):
        record = json.loads(line)
        picked = pick(record=record, rng=random.Random(seed + record["row"]))
        if picked:
            stratum = "gates" if gate["passes"][record["row"]] and gate["replicates"][record["row"]] else "rest"
            pools[stratum].append((record, picked))

    # 3. Draw each stratum at random and alternate them
    chosen = alternate(drawn=stratified_draw(pools=pools, n=n_items, rng=rng))

    # 4. Build the items and the key that links them back to the features
    items, key = [], {}
    for i, (record, picked, stratum, prob) in enumerate(chosen, 1):
        item = build_item(i=i, record=record, picked=picked, processes=processes)
        items.append(item)
        key[item["id"]] = {
            "row": record["row"], "layer": record["layer"], "feature": record["feature"], "stratum": record["stratum"], "stratum_sampled": stratum, "inclusion_prob": prob,
            "skew_val": gate["skew_val"][record["row"]], "qwen_tag": tags[record["row"]],
        }

    # 5. Write the round
    data = {"intro": prompt.split("Dataset names and generation processes:")[0].strip(), "question": QUESTION, "labels": LABELS, "items": items}
    digest = write_round(name="round3", data=data, key=key)
    print(f"round3: {len(items)} items, hash {digest}, population { {s: len(p) for s, p in pools.items()} }")


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    {"snippets": lambda: snippets(seed=args.seed), "build": lambda: build(n_items=args.n_items, seed=args.seed)}[args.step]()


if __name__ == "__main__":
    main()
