"""Builds one annotation round: draws the features, takes the snippets of each, and writes items.json, key.json and the standalone page (annotations.output). The settings of every round are in ROUNDS.
Rounds 1 to 3 are frozen; their settings stay so that --check shows the code still reproduces their files (nothing is written). Round 4 draws 25 features that pass both filters of hackability.ds_filters and 25 that do not, at random
and in random order, among the eligible features of the full val split; the snippets are computed only for a random reserve of each group (RESERVE), which keeps the draw uniform.
Run: python -m annotations.build --round round4 --step snippets (ds-venv, CPU), then --step build; python -m annotations.build --round round3 --check
`--round round4/all` does the same for every eligible feature (no draw, no page): steps snippets and build, then python -m annotations.llm --name round4/all --runs 1."""
import json
import random
from dataclasses import dataclass, field

from transformers import HfArgumentParser

from annotations.files import read_json, read_text
from annotations.output import with_hash, write_round
from annotations.render import half_up, render_datasets
from annotations.sampling import alternate, stratified_draw
from annotations.settings import EXPORT, HERE, LABELS
from annotations.snippets import PER_SIDE, candidates, dataset_processes, pick
from hackability.ds_tag import examples


RESERVE  = 60
WINDOW   = 20
QUESTION = {"round2": "Is this feature a dataset generation artifact?", "round3": "Is this feature a dataset generation artifact?", "round4": "Is this feature a generation artifact?"}


# --- Arguments ---
@dataclass
class Arguments:
    round: str   = field(default="round4", metadata={"help": "round1 to round4, or round4/all, the folder inside annotations/"})
    step: str    = field(default="build", metadata={"help": "snippets: write the snippets of the candidate features, build: draw the items and write the round"})
    n_items: int = field(default=50, metadata={"help": "Features to annotate"})
    check: bool  = field(default=False, metadata={"help": "Build in memory and compare with the files of the round instead of writing them"})


# --- Numeric results each round draws from ---
def old_group(ctx, row):
    return "gates" if ctx["stats"]["passes"][row] and ctx["stats"]["replicates"][row] else "rest"


def new_group(ctx, row):
    return "likely" if ctx["stats"]["likely"][row] else "unlikely"


def old_rows(ctx, seed):
    return candidates()[1]


def new_rows(ctx, seed):
    # a random reserve of each group, the same in the snippets and build steps
    rng = random.Random(seed)
    return {row for rows in ctx["groups"].values() for row in rng.sample(population=rows, k=RESERVE)}


def all_rows(ctx, seed):
    return {row for rows in ctx["groups"].values() for row in rows}


def key_extra(ctx, row):
    stats = ctx["stats"]
    return {name: stats[name][row] for name in ("n_val", "n_test_in", "skew_test", "k_half")}


# --- The pool of features with their snippets, by group ---
def pool_description(ctx, name, seed):
    # round 1: the 5 + 5 snippets as the file has them
    pools = {"gates": [], "rest": []}
    for line in open(ctx["snippets"]):
        record = json.loads(line)
        shown  = record["inside"] + record["outside"]
        picked = {label: [x for x in shown if x["label"] == label] for label in ("human", "AI")}
        if len(picked["human"]) == 5 and len(picked["AI"]) == 5 and ctx["terse"][record["row"]].strip():
            pools[old_group(ctx=ctx, row=record["row"])].append((record, picked))
    return pools


def pool_picked(ctx, name, seed):
    # rounds 2 to 4: the features that have 10 snippets per class
    pools = {group: [] for group in ctx["groups"]}
    for line in open(ctx["snippets"]):
        record = json.loads(line)
        picked = pick(record=record, rng=random.Random(seed + record["row"]))
        if picked:
            pools[ROUNDS[name]["group"](ctx=ctx, row=record["row"])].append((record, picked))
    return pools


# --- The items ---
def stratum_example(x, record):
    skew, share = record["stratum_stats"][x["dataset"]]
    return {"text": x["text"].replace("\\n", "\n"), "act_z": half_up(value=(x["act"] - record["act_mean"]) / record["act_std"]), "stratum_skew": half_up(value=100 * skew, places=1), "stratum_share": half_up(value=100 * share, places=1)}


def example_round2(x, record, processes):
    return {"text": x["text"].replace("\\n", "\n"), "act": x["act"], "dataset": processes[x["dset"]]["name"], "skew": half_up(value=record["dataset_skew"][x["dset"]])}


def example_round3(x, record, processes):
    return {**stratum_example(x=x, record=record), "dataset": processes[x["dset"]]["name"], "domain": x["dataset"].split("/", 1)[1]}


def example_round4(x, record, processes):
    return {**stratum_example(x=x, record=record), "stratum": x["dataset"]}


def item_description(i, record, picked, ctx, rng, name):
    rng.shuffle(x=picked["human"])
    rng.shuffle(x=picked["AI"])
    texts = {key: [x["text"].replace("\\n", "\n") for x in picked[label]] for key, label in (("human", "human"), ("ai", "AI"))}
    return {"id": f"i{i:02d}", "description": ctx["terse"][record["row"]].strip(), **texts}


def item_picked(i, record, picked, ctx, rng, name):
    spec     = ROUNDS[name]
    examples = {key: [spec["example"](x=x, record=record, processes=ctx.get("processes")) for x in picked[label]] for key, label in (("human", "human"), ("ai", "AI"))}
    item     = {"id": f"i{i:02d}", **examples}
    if ctx.get("processes"):
        codes = sorted({x["dset"] for x in picked["human"] + picked["AI"]}, key=lambda code: ctx["processes"][code]["name"])
        item["processes"] = [ctx["processes"][c] for c in codes]
    if spec.get("prompt_text"):
        item["prompt_text"] = render_datasets(template=ctx["prompt"], item=item)
    return item


# --- The order of the drawn features ---
def alternated(drawn, rng):
    return alternate(drawn=drawn)


def shuffled(drawn, rng):
    chosen = [x for group in drawn.values() for x in group]
    rng.shuffle(x=chosen)
    return chosen


ROUNDS = {
    "round1": {"seed": 0, "snippets": "ds_examples.jsonl", "stats": "ds_artifact.json", "group": old_group, "pool": pool_description, "item": item_description, "order": alternated, "prompt_in_data": True},
    "round2": {"seed": 0, "snippets": "ds_examples_round2.jsonl", "stats": "ds_artifact.json", "group": old_group, "pool": pool_picked, "item": item_picked, "order": alternated, "rows": old_rows,
               "examples": {"ctx": 165}, "processes": "dataset_generation.json", "example": example_round2, "prompt_text": True, "prompt_in_data": True, "intro_end": "Dataset names and generation processes:"},
    "round3": {"seed": 1, "snippets": "ds_examples_round3.jsonl", "stats": "ds_artifact.json", "group": old_group, "pool": pool_picked, "item": item_picked, "order": alternated, "rows": old_rows,
               "examples": {"window_tokens": WINDOW}, "seeded_snippets": True, "processes": "round3/dataset_generation_oneline.json", "example": example_round3, "intro_end": "Dataset names and generation processes:"},
    "round4": {"seed": 2, "snippets": "ds_examples_round4.jsonl", "stats": "ds_filters.json", "group": new_group, "pool": pool_picked, "item": item_picked, "order": shuffled, "rows": new_rows,
               "examples": {"window_tokens": WINDOW, "other_strata": True}, "seeded_snippets": True, "example": example_round4, "intro_end": "Human example 1 (", "group_key": "group", "key_extra": key_extra},
}
# round 4 on all features: every eligible feature with the round 4 prompt and snippets, no draw and no page for humans (annotated by Qwen only)
ROUNDS["round4/all"] = {**ROUNDS["round4"], "snippets": "ds_examples_round4_all.jsonl", "rows": all_rows, "everything": True}


def load(name, spec):
    # the numeric results, the old tags and what the items need besides the snippets
    ctx = {"snippets": f"{EXPORT}/{spec['snippets']}", "stats": read_json(path=f"{EXPORT}/{spec['stats']}"), "tags": read_json(path=f"{EXPORT}/ds_tags.json")["tag"], "prompt": read_text(path=f"{HERE}/{name.split('/')[0]}/prompt.txt").rstrip("\n")}
    if name == "round1":
        ctx["terse"] = read_json(path=f"{EXPORT}/ds_features.json")["terse"]
    if "processes" in spec:
        ctx["processes"] = dataset_processes(path=f"{HERE}/{spec['processes']}")
    if name.startswith("round4"):
        stats = ctx["stats"]
        eligible = [row for row, ok in enumerate(stats["eligible"]) if ok]
        ctx["groups"] = {"likely": [r for r in eligible if stats["likely"][r]], "unlikely": [r for r in eligible if not stats["likely"][r]]}
    else:
        ctx["groups"] = {"gates": [], "rest": []}
    return ctx


def snippets(name, spec, ctx):
    rows = spec["rows"](ctx=ctx, seed=spec["seed"])
    print(len(rows), "features", flush=True)
    kwargs = dict(spec["examples"])
    if spec.get("seeded_snippets"):
        kwargs["random_state"] = spec["seed"]
    if name.startswith("round4"):
        kwargs["dominant"] = ctx["stats"]["stratum"]
    examples(rows=rows, n_in=PER_SIDE, n_out=PER_SIDE, out=ctx["snippets"], extra=True, multi=True, **kwargs)


def build(name, spec, ctx, n_items, check):
    rng   = random.Random(spec["seed"])
    pools = spec["pool"](ctx=ctx, name=name, seed=spec["seed"])
    population = {group: len(rows) for group, rows in ctx["groups"].items()} if name.startswith("round4") else None
    if spec.get("everything"):
        chosen = [(record, picked, group, 1.0) for group, pool in pools.items() for record, picked in pool]
    else:
        chosen = spec["order"](drawn=stratified_draw(pools=pools, n=n_items, rng=rng, population=population), rng=rng)

    # the items and the key that links them back to the features
    items, key = [], {}
    for i, (record, picked, group, prob) in enumerate(chosen, 1):
        item = spec["item"](i=i, record=record, picked=picked, ctx=ctx, rng=rng, name=name)
        items.append(item)
        row  = record["row"]
        key[item["id"]] = {
            "row": row, "layer": record["layer"], "feature": record["feature"], "stratum": record["stratum"], spec.get("group_key", "stratum_sampled"): group, "inclusion_prob": prob,
            "skew_val": ctx["stats"]["skew_val"][row], "qwen_tag": ctx["tags"][row], **spec.get("key_extra", lambda ctx, row: {})(ctx=ctx, row=row),
        }

    data = {"labels": LABELS, "items": items}
    if spec.get("prompt_in_data"):
        data["prompt"] = ctx["prompt"]
    if "intro_end" in spec:
        data |= {"intro": ctx["prompt"].split(spec["intro_end"])[0].strip(), "question": QUESTION[name.split("/")[0]]}
    counts = {group: len(group_pool) for group, group_pool in pools.items()}
    if not check:
        print(f"{name}: {len(items)} items, hash {write_round(name=name, data=data, key=key, page=not spec.get("everything"))}, features with 10 snippets per class {counts}")
        return
    digest = with_hash(data=data)
    old    = read_json(path=f"{HERE}/{name}/items.json")
    print(f"{name}: hash {digest}, in the file {old['hash']}, same items {json.loads(json.dumps(data)) == old}, same key {json.loads(json.dumps(key)) == read_json(path=f'{HERE}/{name}/key.json')}")


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    spec = ROUNDS[args.round]
    ctx  = load(name=args.round, spec=spec)
    if args.step == "snippets":
        snippets(name=args.round, spec=spec, ctx=ctx)
    else:
        build(name=args.round, spec=spec, ctx=ctx, n_items=args.n_items, check=args.check)


if __name__ == "__main__":
    main()
