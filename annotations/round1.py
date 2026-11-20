"""Round 1: the feature description and 5 human and 5 AI snippets per feature, 50 features drawn at random from two strata (numeric artifact tests pass and replicate on test, or not). Run: python -m annotations.round1"""
import json
import random
from dataclasses import dataclass, field

from transformers import HfArgumentParser

from annotations.files import read_json, read_text
from annotations.output import write_round
from annotations.sampling import alternate, stratified_draw
from annotations.settings import EXPORT, HERE, LABELS, SEED


# --- Arguments ---
@dataclass
class Arguments:
    name: str    = field(default="round1", metadata={"help": "Round folder inside annotations/"})
    n_items: int = field(default=50, metadata={"help": "Features to annotate"})


def snippets_by_class(record):
    shown = record["inside"] + record["outside"]
    human = [x for x in shown if x["label"] == "human"]
    ai    = [x for x in shown if x["label"] == "AI"]
    return human, ai


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    rng     = random.Random(SEED)

    # 1. Load the features, the numeric test results and the old tags
    features = read_json(path=f"{EXPORT}/ds_features.json")
    tags     = read_json(path=f"{EXPORT}/ds_tags.json")["tag"]
    gate     = read_json(path=f"{EXPORT}/ds_artifact.json")
    prompt   = read_text(path=f"{HERE}/{args.name}/prompt.txt").rstrip("\n")

    # 2. Pool the features that have 5 + 5 snippets, by stratum
    pools = {"gates": [], "rest": []}
    for k, line in enumerate(open(f"{EXPORT}/ds_examples.jsonl")):
        record    = json.loads(line)
        human, ai = snippets_by_class(record=record)
        if len(human) == 5 and len(ai) == 5 and features["terse"][k].strip():
            stratum = "gates" if gate["passes"][k] and gate["replicates"][k] else "rest"
            pools[stratum].append((k, record, human, ai))

    # 3. Draw each stratum at random and alternate them
    chosen = alternate(drawn=stratified_draw(pools=pools, n=args.n_items, rng=rng))

    # 4. Build the items and the key that links them back to the features
    items, key = [], {}
    for i, (k, record, human, ai, stratum, prob) in enumerate(chosen, 1):
        rng.shuffle(x=human)
        rng.shuffle(x=ai)
        item_id = f"i{i:02d}"
        items.append({
            "id"         : item_id,
            "description": features["terse"][k].strip(),
            "human"      : [x["text"].replace("\\n", "\n") for x in human],
            "ai"         : [x["text"].replace("\\n", "\n") for x in ai],
        })
        key[item_id] = {
            "row": record["row"], "layer": record["layer"], "feature": record["feature"], "qwen_tag": tags[k],
            "skew_val": gate["skew_val"][k], "stratum_sampled": stratum, "inclusion_prob": prob, "stratum": record["stratum"],
        }

    # 5. Write the round
    digest = write_round(name=args.name, data={"prompt": prompt, "labels": LABELS, "items": items}, key=key)
    print(f"{args.name}: {len(items)} items, hash {digest}, population { {s: len(p) for s, p in pools.items()} }")


if __name__ == "__main__":
    main()
