"""Stage 2 of the annotation study. For every feature that Qwen3.8 shortlisted in round 4 (stage 1), Qwen4 first decides whether it really is a generation artifact (it may say it is not, with a reason). If it is, Qwen4 describes it, gives the likely causes and writes a regular expression for it, and revises the regular expression over several rounds.
After each proposal the regular expression runs on all val documents. The model sees its precision and recall against the documents where the feature fires (a development signal only, the evaluation of the final expressions is a separate protocol), a table by stratum, whether it matches the examples it was shown at the start, and matched and missed documents. It can change its verdict after seeing them.
The verdict of a feature is the one of its last proposal. The regular expression of an accepted feature is its round with the best val F1 among the rounds that kept the verdict "artifact". The test split is not used here.
Everything the model outputs is kept: stage2_traces.jsonl has, for every call, the message it was sent, its reasoning, its raw reply, the finish reason and the token usage.
Run (Qwen4 judges on the ports, scripts/qwen4.sh): python -m annotations.extract --step run [--limit 20], then --step final. Rerunning `run` skips the features already in round4/all/stage2.jsonl."""
import json
import random
from collections import Counter
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np
import pandas as pd
import regex
import scipy.sparse as sp
from openai import OpenAI
from transformers import HfArgumentParser

from annotations.files import read_json, read_text, write_json
from annotations.fresh import record
from annotations.render import RENDERERS, fill
from annotations.settings import HERE
from hackability.data import CFG
from hackability.skew import strata_of


W      = CFG["work_dir"]
D      = f"{W}/detectorscope"
FOLDER = f"{HERE}/round4/all"
LAYERS = [7, 13, 17, 22]
CORPUS = {}  # split -> its documents and firing matrices, filled before the worker pool forks
LOCK   = threading.Lock()


# --- Arguments ---
@dataclass
class Arguments:
    step: str       = field(default="run", metadata={"help": "run: decide, propose and revise the regular expressions on val, final: write stage2_final.json, the verdict and chosen proposal of every feature"})
    limit: int      = field(default=0, metadata={"help": "run only this many features, a seeded random draw (0 = all)"})
    rounds: int     = field(default=4, metadata={"help": "Maximum proposals per feature"})
    patience: int   = field(default=2, metadata={"help": "Stop after this many rounds without a better val F1"})
    effort: str     = field(default="high", metadata={"help": "reasoning_effort of Qwen4: xhigh, high, low or off"})
    ports: str      = field(default="8000,8001", metadata={"help": "Ports of the vLLM judges"})
    max_tokens: int = field(default=22000, metadata={"help": "Maximum tokens per answer"})
    threads: int    = field(default=128, metadata={"help": "Features in flight"})
    workers: int    = field(default=64, metadata={"help": "Processes that run the regular expressions"})
    seed: int       = field(default=0, metadata={"help": "Seed of the feature draw and of the examples shown"})


# --- The corpus and the regular expressions ---
def load_split(split):
    # the documents of val or test, and for each layer the sparse (documents x features) matrix by column
    doc     = pd.read_parquet(f"{D}/ours_{split}_parquet/train.parquet", columns=["doc"]).doc.to_numpy()
    samples = pd.read_parquet(f"{W}/samples.parquet").iloc[doc].reset_index(drop=True)
    csc, strata = {}, strata_of(samples)
    for layer in LAYERS:
        p = f"{D}/act_{split}/mmap/layer{layer}"
        crow, col, val, shape = (np.load(f"{p}.{k}.npy") for k in ("crow", "col", "val", "shape"))
        csc[layer] = sp.csr_matrix((val, col, crow), shape=tuple(int(v) for v in shape)).tocsc()
    CORPUS[split] = {"text": samples.text.tolist(), "label": samples.label.to_numpy(), "code": strata.cat.codes.to_numpy(), "names": strata.cat.categories.tolist(), "csc": csc}


def fires(split, layer, feature):
    m    = CORPUS[split]["csc"][layer]
    part = slice(m.indptr[feature], m.indptr[feature + 1])
    mask = np.zeros(m.shape[0], dtype=bool)
    mask[m.indices[part][m.data[part] > 0]] = True
    return mask


def match_chunk(task):
    # the documents lo to hi that the pattern matches; a pattern that is invalid or takes over 1 second on a document raises
    split, pattern, lo, hi = task
    rx = regex.compile(pattern)
    return np.array([rx.search(text, timeout=1) is not None for text in CORPUS[split]["text"][lo:hi]])


def run_regex(pool, split, pattern, size=2000):
    n = len(CORPUS[split]["text"])
    try:
        return np.concatenate(pool.map(match_chunk, [(split, pattern, lo, min(lo + size, n)) for lo in range(0, n, size)])), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def metrics(match, fire):
    # the feature firing is the reference: precision = matches where it fires, recall = firing documents that match; lift = precision over the firing rate
    tp, fp, fn = int((match & fire).sum()), int((match & ~fire).sum()), int((~match & fire).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "n": len(fire), "precision": precision, "recall": recall, "f1": 2 * tp / max(2 * tp + fp + fn, 1), "lift": precision / fire.mean()}


def intervals(met, rng, draws=2000):
    # 95% percentile intervals when the documents are resampled: (tp, fp, fn, tn) is multinomial
    n, tn = met["n"], met["n"] - met["tp"] - met["fp"] - met["fn"]
    tp, fp, fn, _ = rng.multinomial(n, [met["tp"] / n, met["fp"] / n, met["fn"] / n, tn / n], size=draws).T
    values = {"precision": tp / np.maximum(tp + fp, 1), "recall": tp / np.maximum(tp + fn, 1), "f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1)}
    return {name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for name, v in values.items()}


# --- What the model is shown after a proposal ---
def one_line(text, limit):
    return text[:limit].replace("\n", "⏎")


def examples_shown(rx, item):
    lines = []
    for who, key in (("Human", "human"), ("AI", "ai")):
        for i, example in enumerate(item[key], 1):
            try:
                found = rx.search(example["text"].replace("<<", "").replace(">>", ""), timeout=1)
            except TimeoutError:
                found = None
            lines.append(f"- {who} example {i}: " + (f'matched "{one_line(found.group(0), 60)}"' if found else "not matched"))
    return "\n".join(lines)


def strata_table(match, fire, split, top=6):
    corpus = CORPUS[split]
    count  = lambda mask: np.bincount(corpus["code"][mask], minlength=len(corpus["names"]))
    f, m, both = count(fire), count(match), count(match & fire)
    return "\n".join(f"- {corpus['names'][i]}: the feature fires on {f[i]} texts, the regex matches {m[i]}, both {both[i]}" for i in np.argsort(-np.maximum(f, m))[:top])


def feedback(pattern, match, fire, item, rng):
    corpus, met = CORPUS["val"], metrics(match=match, fire=fire)
    rx          = regex.compile(pattern)
    extra       = lambda mask: rng.sample(population=np.flatnonzero(mask).tolist(), k=min(5, int(mask.sum())))
    wrong       = []
    for i in extra(match & ~fire):
        try:
            found = rx.search(corpus["text"][i], timeout=1)
            wrong.append(f"- {corpus['names'][corpus['code'][i]]}: ...{one_line(corpus['text'][i][max(found.start() - 100, 0):found.end() + 100], 260)}...")
        except Exception:
            pass
    missed = [f"- {corpus['names'][corpus['code'][i]]}: {one_line(corpus['text'][i], 250)}..." for i in extra(fire & ~match)]
    return (f"Results of your regular expression on the {met['n']} documents of the corpus:\n"
            f"- The feature fires on {met['tp'] + met['fn']} documents ({100 * fire.mean():.2f}%). The regex matches {met['tp'] + met['fp']}.\n"
            f"- Precision (matches where the feature fires): {met['precision']:.3f}. Recall (documents where the feature fires that the regex matches): {met['recall']:.3f}. F1: {met['f1']:.3f}. Precision is {met['lift']:.1f} times the firing rate.\n"
            f"- By stratum, the strata where the feature fires or the regex matches most:\n{strata_table(match=match, fire=fire, split='val')}\n\n"
            f"The examples you were shown at the start:\n{examples_shown(rx=rx, item=item)}\n\n"
            f"Matches where the feature does not fire (up to 5, around the match):\n{chr(10).join(wrong) or '- none'}\n\n"
            f"Documents where the feature fires and the regex does not match (up to 5, the start of each document):\n{chr(10).join(missed) or '- none'}\n\n"
            "Aim for high precision and high recall. A match where the feature does not fire is not wrong by itself, since the feature may miss some instances, but many of them mean the regex is too broad; a miss means it is too narrow or the pattern is not what the feature detects. "
            'Revise the description, causes and regex if the results show a problem. If the results show that the feature is not a generation artifact (for example the regex has to match a large share of all documents to cover it), set "is_artifact" to false. Reply with the same JSON object, with "done" true only if you want to change nothing.')


# --- The conversation with the model ---
def parse(text):
    # a reply is valid when it has a boolean is_artifact and, if it says artifact, a regular expression
    try:
        out = json.loads(regex.findall(r"\{.*\}", text, regex.S)[-1])
        return out if isinstance(out.get("is_artifact"), bool) and (not out["is_artifact"] or (isinstance(out.get("regex"), str) and out["regex"])) else None
    except Exception:
        return None


def ask_json(client, messages, args, trace):
    # the final text after the thinking and the JSON in it; a reply that cannot be parsed is asked again. Every attempt is written to the traces file
    for attempt in range(3):
        effort = args.effort if attempt < 2 else "low"  # the last try thinks less, so the answer fits in the budget
        reply  = client.chat.completions.create(
            model="judge", messages=messages, temperature=1.0, top_p=0.95, max_tokens=args.max_tokens,
            extra_body={"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"reasoning_effort": effort}})
        choice = reply.choices[0]
        extra  = choice.message.model_extra or {}
        raw    = choice.message.content or ""
        with LOCK, open(f"{FOLDER}/stage2_traces.jsonl", "a") as f:
            f.write(json.dumps({**trace, "attempt": attempt, "effort": effort, "user": messages[-1]["content"], "reasoning": getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None) or extra.get("reasoning_content") or extra.get("reasoning"),
                                "content": raw, "finish_reason": choice.finish_reason, "usage": reply.usage.model_dump() if reply.usage else None}, ensure_ascii=False) + "\n")
        final = raw.split("</think>")[-1].strip()
        if parse(text=final):
            return final, parse(text=final)
    return None, None


def run_feature(job, pool, args, prompt):
    client, item, info, reason = job
    rng      = random.Random(args.seed + info["row"])
    fire     = fires(split="val", layer=info["layer"], feature=info["feature"])
    text     = fill(text=fill(text=RENDERERS["round4"](template=prompt, item=item), old="[REASON]", new=reason), old="[FIRING]", new=f"{100 * fire.mean():.2f}%")
    messages = [{"role": "user", "content": text}]
    rounds, best, stale = [], None, 0
    for r in range(1, args.rounds + 1):
        final, proposal = ask_json(client=client, messages=messages, args=args, trace={"id": info["id"], "turn": r})
        if proposal is None:
            rounds.append({"round": r, "error": "no reply with a JSON object"})
            break
        messages.append({"role": "assistant", "content": final})
        if not proposal["is_artifact"]:
            rounds.append({"round": r, "proposal": proposal})
            break
        match, error = run_regex(pool=pool, split="val", pattern=proposal["regex"])
        if error:
            rounds.append({"round": r, "proposal": proposal, "error": error})
            messages.append({"role": "user", "content": f"Your regular expression failed: {error}. Fix it and reply with the same JSON object."})
            continue
        met = metrics(match=match, fire=fire)
        rounds.append({"round": r, "proposal": proposal, "val": met})
        stale = 0 if best is None or met["f1"] > best["val"]["f1"] + 1e-3 else stale + 1
        if best is None or met["f1"] > best["val"]["f1"]:
            best = rounds[-1]
        if (r > 1 and proposal.get("done")) or stale >= args.patience or r == args.rounds:
            break
        messages.append({"role": "user", "content": feedback(pattern=proposal["regex"], match=match, fire=fire, item=item, rng=rng)})
    last    = rounds[-1].get("proposal") if rounds else None
    verdict = "failed" if last is None else "artifact" if last["is_artifact"] else "not_artifact"
    with LOCK, open(f"{FOLDER}/stage2.jsonl", "a") as f:
        f.write(json.dumps({"id": info["id"], "row": info["row"], "layer": info["layer"], "feature": info["feature"], "stage1_reason": reason, "verdict": verdict, "verdict_reason": (last or {}).get("verdict_reason"), "best": best, "rounds": rounds}, ensure_ascii=False) + "\n")


# --- The two steps ---
def finished():
    try:
        return [json.loads(line) for line in open(f"{FOLDER}/stage2.jsonl")]
    except FileNotFoundError:
        return []


def propose(args):
    load_split(split="val")
    pool    = Pool(args.workers)
    prompt  = read_text(path=f"{FOLDER}/stage2_prompt.txt").rstrip("\n")
    items   = {x["id"]: x for x in read_json(path=f"{FOLDER}/items.json")["items"]}
    key     = read_json(path=f"{FOLDER}/key.json")
    labels  = read_json(path=f"{FOLDER}/ann_qwen.json")["labels"]
    done    = {r["id"] for r in finished()}
    todo    = [i for i, v in labels.items() if v["label"] == "artifact" and i not in done]
    random.Random(args.seed).shuffle(todo)
    todo    = todo[:args.limit] if args.limit else todo
    clients = [OpenAI(base_url=f"http://localhost:{port}/v1", api_key="x", timeout=3600) for port in args.ports.split(",")]
    jobs    = [(clients[k % len(clients)], items[i], {"id": i, **key[i]}, labels[i]["reason"]) for k, i in enumerate(todo)]
    print(len(jobs), "features", flush=True)
    with ThreadPoolExecutor(max_workers=args.threads) as threads:
        list(threads.map(lambda job: run_feature(job=job, pool=pool, args=args, prompt=prompt), jobs))


def final(args):
    # the verdict and chosen proposal of every feature, without the rounds (those stay in stage2.jsonl)
    out = [{k: v for k, v in r.items() if k != "rounds"} for r in finished()]
    write_json(obj=out, path=f"{FOLDER}/stage2_final.json", ensure_ascii=False, indent=1)
    record(output=f"{FOLDER}/stage2_final.json", inputs=[f"{FOLDER}/{n}" for n in ("items.json", "key.json", "ann_qwen.json", "stage2_prompt.txt", "stage2.jsonl")], code=["annotations/extract.py", "annotations/render.py"], models={"writer": "Qwen/Qwen4-35B-A3B-FP8", "server": "vLLM 0.35.0rc1.dev461 with transformers 5.27.0"})
    print(len(out), "features:", dict(Counter(o["verdict"] for o in out)))


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()
    propose(args=args) if args.step == "run" else final(args=args)


if __name__ == "__main__":
    main()
