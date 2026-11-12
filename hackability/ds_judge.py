"""Runs the DetectorScope library's auto-interpretation stage (`python -m detectorscope.autointerpret`, same arguments) with our local judge in place of Gemini: the library's `GeminiGenerator` is replaced by a client of the
vLLM servers of scripts/judges.sh (ports from DS_PORTS, default 8000-8003), nothing else of the library changes. The model name given with -m only has to be one the library accepts and is ignored; sampling is the library's
(temperature 1, top-p 0.95, top-k 64)."""
import os
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import detectorscope.model.gemini as gemini
from openai import OpenAI

PORTS = [int(p) for p in os.environ.get("DS_PORTS", "8000,8001,8002,8003").split(",")]
CLIENTS = [OpenAI(base_url=f"http://localhost:{p}/v1", api_key="x", timeout=600) for p in PORTS]


class LocalGenerator:
    def __init__(self, model_name=None):
        self.model_name = model_name

    def _one(self, i, prompt):
        for _ in range(5):
            try:
                r = CLIENTS[i % len(CLIENTS)].chat.completions.create(
                    model="judge", messages=[{"role": "user", "content": prompt}], temperature=1.0, top_p=0.95, max_tokens=1500,
                    extra_body={"top_k": 64, "chat_template_kwargs": {"enable_thinking": False}})
                return r.choices[0].message.content or ""
            except Exception as e:
                print(f"Generation Error: {e}", flush=True)
        return ""

    def generate(self, prompts, config=None):  # response objects with .text, as the library reads them
        return [SimpleNamespace(text=t) for t in self.async_generate(prompts)]

    def async_generate(self, prompts, config=None):  # texts aligned with the prompts, "" where generation failed
        with ThreadPoolExecutor(32) as ex:
            return list(ex.map(lambda a: self._one(*a), enumerate(prompts)))


gemini.GeminiGenerator = LocalGenerator
if __name__ == "__main__":
    sys.argv[0] = "detectorscope.autointerpret"
    runpy.run_module("detectorscope.autointerpret", run_name="__main__")
