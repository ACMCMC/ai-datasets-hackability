import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import torch
from openai import OpenAI
from sklearn.metrics import roc_auc_score

from hackability.data import CFG

A = CFG["autointerp"]
CLIENTS = [OpenAI(base_url=f"http://localhost:{8000 + i}/v1", api_key="x") for i in range(A["n_servers"])]
W = CFG["work_dir"]


def ask(i, prompt, max_tokens):
    r = CLIENTS[i % len(CLIENTS)].chat.completions.create(
        model="judge", messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    return r.choices[0].message.content.strip()


def cell_texts(ev, texts):
    md, m0, m1 = (ev["meta"][k].to_numpy() for k in ("doc", "c0", "c1"))
    return lambda j: texts[int(md[j])][int(m0[j]):int(m1[j])].replace("\n", "\\n")


def evidence(ev, cell, c, split=0):
    """Top cells of concept c inside its dominant stratum (both labels merged; split 0 = val, 1 = test), deduped by text with repeat counts, descending activation."""
    v, i = ev["V"][c, split].flatten(), ev["I"][c, split].flatten()
    seen, out = {}, []
    for k in v.argsort(descending=True).tolist():
        if v[k] <= 0:
            break
        t = cell(int(i[k]))
        if t in seen:
            out[seen[t]][1] += 1
        else:
            seen[t] = len(out)
            out.append([t, 1])
    return out


def describe(i, ev):
    shown = "\n".join(f"- {t!r} (x{n})" for t, n in ev[:A["n_examples"]])
    return ask(i, "These 16-token text snippets all strongly activate one feature of a text encoder. "
                  "(xN = the identical snippet occurs N times among the top activations; a snippet that repeats many times is strong evidence.)\n"
                  f"{shown}\n\nIn one sentence, say what the snippets have in common: a repeated string, a shared structure or markup, or a shared kind of text. "
                  "If one snippet or string makes up most of the list (see xN), describe it and ignore the stray others. "
                  "Quote strings exactly as they appear, and never quote text that is not in the snippets. "
                  "If the snippets truly share nothing, answer exactly: No consistent pattern.", 80)


KINDS = {"template": "text pasted from a prompt, instruction, template, boilerplate, footer, signature or disclaimer",
         "format": "markup, escape sequences, whitespace/newline layout, punctuation or tokenization spacing, encoding or other formatting of how the text was stored",
         "content": "topic, vocabulary, ordinary writing style, rhetoric, or content that people or models naturally write",
         "mixed": "the snippets share no consistent pattern"}


def kind(i, desc, ev):
    if desc.lower().startswith("no consistent pattern"):
        return "mixed"
    shown = "\n".join(f"- {t!r}" for t, _ in ev[:8])
    a = ask(i, f"Feature description: {desc}\nExample snippets:\n{shown}\n\nWhich best describes what the feature responds to?\n"
               + "\n".join(f"{k}: {v}" for k, v in KINDS.items()) + "\nAnswer with one word: template, format, content or mixed.", 4).lower()
    return next((k for k in KINDS if a.startswith(k)), "mixed")


def quotes_ok(desc, ev):
    """Every quoted string of the description must occur verbatim in the evidence the judge was shown."""
    blob = "\n".join(t for t, _ in ev).lower()
    return all(q.lower() in blob for q in re.findall(r'["`]([^"`]{6,})["`]', desc) if "[" not in q and "..." not in q)


def score(i, desc, pos, neg):
    """Does the description separate held-out top cells (test documents) from random cells? AUROC of the judge's yes/no match."""
    items = [(t, 1) for t in pos] + [(t, 0) for t in neg]
    random.Random(i).shuffle(items)
    pred = [int(ask(i, f"Feature description: {desc}\n\nSnippet: {t!r}\n\nDoes the snippet match the description? Answer 1 (match) or 0 (no match) only.", 3).startswith("1"))
            for t, _ in items]
    y = [l for _, l in items]
    return roc_auc_score(y, pred) if len(set(y)) > 1 and len(set(pred)) > 1 else 0.5


def main():
    ev = torch.load(f"{W}/evidence.pt", weights_only=False)
    stats = pd.read_parquet(f"{W}/concept_stats.parquet")
    texts = pd.read_parquet(f"{W}/samples.parquet", columns=["text"]).text.tolist()
    cell = cell_texts(ev, texts)
    todo = stats.index[stats.n_in >= CFG["contamination"]["min_fire"]].tolist()  # every concept with enough val support in its dominant stratum

    def job(k):
        c = todo[k]
        e = evidence(ev, cell, c)
        desc = describe(k, e)
        return {"concept": c, "description": desc, "kind": kind(k, desc, e), "quotes_ok": quotes_ok(desc, e), "n_distinct": len(e),
                "examples": json.dumps([t for t, _ in e[:5]])}

    with ThreadPoolExecutor(A["workers"]) as ex:
        res = list(ex.map(job, range(len(todo))))
    out = stats.join(pd.DataFrame(res).set_index("concept"), how="inner").sort_values("entropy")
    out.to_parquet(f"{W}/autointerp_first.parquet")
    # held-out description check, for the artifact candidates only: positives are the concept's top cells in test documents
    from hackability.contamination import candidates
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    cand = candidates(docs, (docs.dataset + "/" + docs.domain).astype("category"), out)[0].index.tolist()
    rng, n_cells = random.Random(CFG["seed"]), len(ev["meta"])

    def check(k):
        c = cand[k]
        pos = [t for t, _ in evidence(ev, cell, c, split=1)][:A["n_counter"] * 2]
        neg = [cell(rng.randrange(n_cells)) for _ in range(len(pos))]
        return score(k, out.description[c], pos, neg) if len(pos) >= 3 else float("nan")

    with ThreadPoolExecutor(A["workers"]) as ex:
        out.loc[cand, "fidelity"] = list(ex.map(check, range(len(cand))))
    out.to_parquet(f"{W}/autointerp_first.parquet")
    print(out[["top_stratum", "ai_frac_top", "kind", "n_distinct", "description"]].head(40).to_string())


if __name__ == "__main__":
    main()
