"""Selection logic shared by rounds 2 and 3: the candidate features, the 10 snippets per class, and the dataset descriptions."""
from annotations.files import read_json
from annotations.names import DATASETS
from annotations.settings import EXPORT
from hackability.data import CFG


PER_SIDE = 10
N_IN     = 5


def candidates():
    gate = read_json(path=f"{EXPORT}/ds_artifact.json")
    test = CFG["contamination"]
    rows = {i for i in range(len(gate["n_val"])) if gate["n_val"][i] >= test["min_fire"] and abs(gate["skew_val"][i]) >= test["min_skew"]}
    return gate, rows


def pick(record, rng):
    # 5 inside and 5 outside per class, a shortfall on one side is filled from the other, None if a class has fewer than 10
    picked = {}
    for label in ("human", "AI"):
        inside  = [x for x in record["inside"] if x["label"] == label]
        outside = [x for x in record["outside"] if x["label"] == label]
        near, far = inside[:N_IN], outside[:PER_SIDE - N_IN]
        near += inside[N_IN:][:PER_SIDE - len(near) - len(far)]
        far  += outside[PER_SIDE - N_IN:][:PER_SIDE - len(near) - len(far)]
        chosen = near + far
        if len(chosen) < PER_SIDE:
            return None
        rng.shuffle(x=chosen)
        picked[label] = chosen
    return picked


def dataset_processes(path):
    generation = {x["dataset_name"]: x["generation_process"] for x in read_json(path=path)}
    processes  = {}
    for code, (name, start) in DATASETS.items():
        # the unpack fails unless exactly one entry matches
        (full,) = [k for k in generation if k.startswith(start)]
        processes[code] = {"name": name, "process": generation[full]}
    return processes
