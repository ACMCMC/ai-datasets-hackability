"""Evaluation of the regular expressions of the canonical artifacts, the only protocol we follow. An independent judge (Qwen3.8, not the model that wrote the expressions) reads only the description of an artifact and one TEST document and answers whether the described pattern appears.
Population: the test documents that the expression matches or on which the feature fires (the pool). Two samples of up to `each` documents per artifact, each shown in full (the corpus holds documents of at most 6,000 characters), whatever the expression does with them: documents the expression matches (M) and documents it does not match where the feature fires (U).
The sizes of M and U in the whole test split weight the answers: TP = |M| x (share of M the judge confirms), FP = |M| - TP, FN = |U| x (share of U the judge confirms). Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2 TP / (2 TP + FP + FN), with 95% bootstrap intervals over the judged documents.
The expressions and descriptions were written and chosen on val, the canonical artifact is chosen without the judge, and the test split is used here once. Every judge reply is stored.
Run (judges on the ports, scripts/judges.sh): python -m annotations.validate [--limit 3 --out /some/path.jsonl]. Rerunning skips the artifacts already in the output file."""
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np
import regex
from openai import OpenAI
from transformers import HfArgumentParser

from annotations.extract import CORPUS, FOLDER, finished, fires, load_split, run_regex
from annotations.fresh import record


LOCK   = threading.Lock()
PROMPT = ("Below is the description of a pattern that some texts of a corpus contain, followed by one text. Newlines in the text are written as \\n.\n\n"
          "Pattern: {name}. {description}\n\nText:\n```\n{text}\n```\n\nDoes the pattern described above appear in this text? Answer with exactly one word: yes or no.")


@dataclass
class Arguments:
    out: str      = field(default=f"{FOLDER}/validation_test.jsonl", metadata={"help": "Output file, one line per artifact"})
    limit: int    = field(default=0, metadata={"help": "Validate only this many artifacts, a seeded random draw (0 = all)"})
    each: int     = field(default=50, metadata={"help": "Documents judged per sample"})
    ports: str    = field(default="8000,8001", metadata={"help": "Ports of the vLLM judges"})
    threads: int  = field(default=16, metadata={"help": "Artifacts in flight"})
    workers: int  = field(default=64, metadata={"help": "Processes that run the regular expressions"})
    seed: int     = field(default=0, metadata={"help": "Seed of the document draw"})


def ask(client, prompt):
    # the raw reply and the first yes or no in it (None when there is none)
    raw   = client.chat.completions.create(model="judge", messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=32, extra_body={"chat_template_kwargs": {"enable_thinking": False}}).choices[0].message.content or ""
    found = regex.search(r"\b(yes|no)\b", raw.lower())
    return raw, None if found is None else found.group(1) == "yes"


def estimate(m_yes, u_yes, n_m, n_u):
    # TP, FP, FN in the pool from the judged shares and the sizes of the strata; precision, recall and F1 of the pool
    tp = n_m * (np.mean(m_yes, -1) if m_yes.shape[-1] else 0.0)
    fp, fn = n_m - tp, n_u * (np.mean(u_yes, -1) if u_yes.shape[-1] else 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)}


def validate(job, pool, args):
    client, row = job
    proposal, rng = row["best"]["proposal"], random.Random(args.seed + row["row"])
    match, error  = run_regex(pool=pool, split="test", pattern=proposal["regex"])
    if error:
        return {"id": row["id"], "error": error}
    fire      = fires(split="test", layer=row["layer"], feature=row["feature"])
    in_m, in_u = np.flatnonzero(match), np.flatnonzero(~match & fire)
    sample    = {"M": rng.sample(in_m.tolist(), k=min(args.each, len(in_m))), "U": rng.sample(in_u.tolist(), k=min(args.each, len(in_u)))}
    texts     = CORPUS["test"]["text"]
    docs      = [(k, i) for k, ids in sample.items() for i in ids]
    prompts   = [PROMPT.format(name=proposal["artifact"], description=proposal["description"], text=texts[i].replace("\n", "\\n")) for _, i in docs]
    with ThreadPoolExecutor(max_workers=8) as inner:
        replies = list(inner.map(lambda p: ask(client=client, prompt=p), prompts))
    yes   = {k: np.array([r[1] for (kk, _), r in zip(docs, replies) if kk == k and r[1] is not None], dtype=float) for k in sample}
    n_m, n_u = len(in_m), len(in_u)
    point = {k: float(v) for k, v in estimate(m_yes=yes["M"], u_yes=yes["U"], n_m=n_m, n_u=n_u).items()}
    rng_np = np.random.default_rng(args.seed + row["row"])
    boot   = estimate(m_yes=rng_np.choice(yes["M"], size=(2000, len(yes["M"]))) if len(yes["M"]) else np.zeros((2000, 0)), u_yes=rng_np.choice(yes["U"], size=(2000, len(yes["U"]))) if len(yes["U"]) else np.zeros((2000, 0)), n_m=n_m, n_u=n_u)
    return {"id": row["id"], "row": row["row"], "layer": row["layer"], "feature": row["feature"], "artifact": proposal["artifact"], "regex": proposal["regex"], "n_test": len(texts), "matched": n_m, "unmatched_firing": n_u, "judged": {k: len(v) for k, v in yes.items()},
            "confirmed": {k: int(v.sum()) for k, v in yes.items()}, **point, "ci": {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boot.items()},
            "replies": [[k, i, r[0], r[1]] for (k, i), r in zip(docs, replies)]}


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    load_split(split="test")
    pool    = Pool(args.workers)
    clusters = json.load(open(f"{FOLDER}/stage3_clusters.json"))
    canonical = {clusters["ids"][k] for k in clusters["levels"]["variant"]["canonical"].values()}
    try:
        done = {json.loads(line)["id"] for line in open(args.out)}
    except FileNotFoundError:
        done = set()
    rows = [{"id": r["id"], **{k: r[k] for k in ("row", "layer", "feature", "best")}} for r in finished() if r["id"] in canonical and r["id"] not in done]
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.limit] if args.limit else rows
    clients = [OpenAI(base_url=f"http://localhost:{port}/v1", api_key="x", timeout=600) for port in args.ports.split(",")]
    print(len(rows), "artifacts", flush=True)

    def run(job):
        result = validate(job=job, pool=pool, args=args)
        with LOCK, open(args.out, "a") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=args.threads) as threads:
        list(threads.map(run, [(clients[k % len(clients)], row) for k, row in enumerate(rows)]))
    scored = [r for r in map(json.loads, open(args.out)) if "f1" in r]
    for name in ("precision", "recall", "f1"):
        print(name, "quartiles over", len(scored), "artifacts:", np.round(np.nanpercentile([r[name] for r in scored], [25, 50, 75]), 2).tolist())
    record(output=args.out, inputs=[f"{FOLDER}/stage2_final.json", f"{FOLDER}/stage3_clusters.json"], code=["annotations/validate.py", "annotations/extract.py"], models={"judge": "Qwen/Qwen3.8-27B-FP8"})


if __name__ == "__main__":
    main()
