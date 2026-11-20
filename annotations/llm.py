"""Annotates a round with Qwen3.8-27B through the vLLM judges of scripts/judges.sh. The user message is the exact prompt the humans read (prompt.txt of the round rendered for each item by annotations.render); the answer format is the only addition, in the system message.
Settings are the model card's for thinking mode (thinking on, temperature 1.0, top_p 0.95, top_k 20, min_p 0). The reply holds the thinking before </think>. Each item is answered `runs` times; ann_qwen.json has the majority answer as the label (ties go to artifact).
Run: python -m annotations.llm --name round2"""
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from openai import OpenAI
from transformers import HfArgumentParser

from annotations.files import read_json, read_text, write_json
from annotations.render import RENDERERS
from annotations.settings import HERE


SYSTEM = (
    "Think it through, then finish your reply with exactly two lines. First `ANSWER: artifact` if the feature is just a dataset generation artifact, "
    "or `ANSWER: not artifact` if it is a real AI or human feature. Second `REASON: ` and a short justification of 1 or 2 sentences."
)


# --- Arguments ---
@dataclass
class Arguments:
    name: str       = field(default="round2", metadata={"help": "Round folder inside annotations/"})
    runs: int       = field(default=5, metadata={"help": "Answers per item"})
    effort: str     = field(default="medium", metadata={"help": "reasoning_effort: xhigh, medium or low"})
    ports: str      = field(default="8000,8001", metadata={"help": "Ports of the vLLM judges"})
    max_tokens: int = field(default=20000, metadata={"help": "Maximum tokens per answer"})
    threads: int    = field(default=32, metadata={"help": "Parallel requests"})


def ask(client, text, args):
    reply = client.chat.completions.create(
        model       = "judge",
        messages    = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        temperature = 1.0,
        top_p       = 0.95,
        max_tokens  = args.max_tokens,
        extra_body  = {"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": args.effort}},
    ).choices[0].message.content

    # the last match of each tag in the final text, indexing raises when a tag is missing
    final  = reply.split("</think>")[-1]
    answer = re.findall(r"ANSWER:\s*(not artifact|artifact)", final, re.I)[-1]
    reason = re.findall(r"REASON:\s*(.+)", final, re.S)[-1]
    return answer.lower().replace(" ", "_"), reason.strip()


def main():
    (args,) = HfArgumentParser(Arguments).parse_args_into_dataclasses()

    # 1. Load the round and connect to the judges
    data    = read_json(path=f"{HERE}/{args.name}/items.json")
    prompt  = read_text(path=f"{HERE}/{args.name}/prompt.txt").rstrip("\n")
    clients = [OpenAI(base_url=f"http://localhost:{port}/v1", api_key="x", timeout=3600) for port in args.ports.split(",")]

    # 2. Ask every item `runs` times, spreading the requests over the judges
    jobs = []
    for k, item in enumerate(data["items"]):
        text = RENDERERS[args.name](template=prompt, item=item)
        jobs += [(clients[(k + r) % len(clients)], text) for r in range(args.runs)]
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        answers = list(pool.map(lambda job: ask(client=job[0], text=job[1], args=args), jobs))

    # 3. Majority label per item, with the reason of the first run that gave it
    labels = {}
    for k, item in enumerate(data["items"]):
        runs  = answers[k * args.runs:(k + 1) * args.runs]
        votes = Counter(answer for answer, _ in runs)
        label = "artifact" if votes["artifact"] >= votes["not_artifact"] else "not_artifact"
        labels[item["id"]] = {
            "label"  : label,
            "reason" : next(reason for answer, reason in runs if answer == label),
            "runs"   : [answer for answer, _ in runs],
            "reasons": [reason for _, reason in runs],
        }

    # 4. Write the annotations in the format of a human export
    out = {"format": "artifact-irr-v1", "hash": data["hash"], "annotator": f"qwen3.8-27b-{args.effort}", "labels": labels}
    write_json(obj=out, path=f"{HERE}/{args.name}/ann_qwen.json", ensure_ascii=False, indent=1)
    print(Counter(v["label"] for v in labels.values()))


if __name__ == "__main__":
    main()
