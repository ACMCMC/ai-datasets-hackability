"""Annotates a round of annotations.build with Qwen3.8-27B through the vLLM judges of scripts/judges.sh (ports from DS_PORTS, default 8000,8001).
  python -m annotations.llm <round> [runs] [reasoning_effort]
The user message is the prompt of items.json, word for word as the humans read it (annotations.build.render); the answer format is the only addition and goes in the system message. Settings are the model card's for thinking mode
(thinking on, which is the default, temperature 1.0, top_p 0.95, top_k 20, min_p 0, no presence penalty; reasoning_effort medium unless given). The server has no reasoning parser, so the reply holds the thinking before </think>.
Each item is answered `runs` times (default 5); the file written, annotations/<round>/ann_qwen.json, has the same format as a human export with the majority answer as the label (ties go to `artifact`), plus the reason of the first run that gave it and every run's answer and reason."""
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from annotations.build import render

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = ("Think it through, then finish your reply with exactly two lines. First `ANSWER: artifact` if the feature is just a dataset generation artifact, "
          "or `ANSWER: not artifact` if it is a real AI or human feature. Second `REASON: ` and a short justification of 1 or 2 sentences.")


def main(name, runs=5, effort="medium"):
    from openai import OpenAI
    clients = [OpenAI(base_url=f"http://localhost:{p}/v1", api_key="x", timeout=3600) for p in os.environ.get("DS_PORTS", "8000,8001").split(",")]
    data = json.load(open(f"{HERE}/{name}/items.json"))

    def ask(job):
        k, r = job
        text = data["items"][k].get("prompt_text") or render(data["prompt"], data["items"][k])
        for _ in range(3):
            try:
                a = clients[(k + r) % len(clients)].chat.completions.create(
                    model="judge", messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], temperature=1.0, top_p=0.95, max_tokens=20000,
                    extra_body={"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort}}).choices[0].message.content or ""
                final = a.split("</think>")[-1]
                m = re.findall(r"ANSWER:\s*(not artifact|artifact)", final, re.I)
                why = re.findall(r"REASON:\s*(.+)", final, re.S)
                if m and why:
                    return m[-1].lower().replace(" ", "_"), why[-1].strip()
            except Exception as e:
                print("error", k, r, e, flush=True)
        return None, ""

    jobs = [(k, r) for k in range(len(data["items"])) for r in range(runs)]
    with ThreadPoolExecutor(32) as pool:
        res = list(pool.map(ask, jobs))
    labels = {}
    for k, it in enumerate(data["items"]):
        got = res[k * runs:(k + 1) * runs]
        votes = Counter(a for a, _ in got if a)
        label = None if not votes else "artifact" if votes["artifact"] >= votes["not_artifact"] else "not_artifact"
        labels[it["id"]] = {"label": label, "reason": next((t for a, t in got if a == label), ""), "runs": [a for a, _ in got], "reasons": [t for _, t in got]}
    out = {"format": "artifact-irr-v1", "hash": data["hash"], "annotator": f"qwen3.8-27b-{effort}", "labels": labels}
    json.dump(out, open(f"{HERE}/{name}/ann_qwen.json", "w"), ensure_ascii=False, indent=1)
    print("unanswered runs:", sum(a is None for a, _ in res), "of", len(res), Counter(v["label"] for v in labels.values()))


if __name__ == "__main__":
    main(sys.argv[1], *(int(v) for v in sys.argv[2:3]), *sys.argv[3:4])
