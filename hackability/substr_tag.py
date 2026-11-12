"""Tags the shared-substring groups (hackability.substr_rank) as dataset artifacts or not with the local judge, under the same definition and the same two-pass protocol as hackability.ds_tag: the judge sees the string, how often it occurs
in human and AI documents of its dominant stratum and of unrelated datasets (val), and snippets of each. Sub-commands: examples (CPU) writes substr_examples.jsonl; judge (needs the judges of scripts/judges.sh) appends every answer to
substr_tags_raw.jsonl, resumes from it and writes substr_tags.json; the explorer export reads that file."""
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from hackability.concepts import strata_of
from hackability.data import CFG
from hackability.ds_tag import DEFINITION
from hackability.split import load as load_split
from hackability.substr import Index

W = CFG["work_dir"]
CTX, N_IN, N_OUT = 90, 2, 2  # characters of context either side, snippets per class inside the stratum and in other datasets


def examples():
    g = pd.read_pickle(f"{W}/substr_groups.pkl")
    z = np.load(f"{W}/substr_counts.npz")
    cats = list(z["strata"])
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "dataset", "domain", "label"])
    st = strata_of(docs)
    code, y, sp = st.cat.codes.to_numpy(), docs.label.to_numpy(), load_split()
    orig = np.flatnonzero(sp > 0)
    icode, ilabel, isplit = code[orig], y[orig], sp[orig]
    fam = {n: f for f, ns in CFG["domain_family"].items() for n in ns}
    famc = np.array([fam.get(n, n) for n in cats])
    dset = np.array([n.split("/")[0] for n in cats])
    vm = sp == 1
    n_docs = np.array([[int(((code == s) & vm & (y == l)).sum()) for l in (0, 1)] for s in range(len(cats))])  # val documents per stratum and class
    idx = Index(f"{W}/substr_index")
    rng = random.Random(CFG["seed"])
    out = open(f"{W}/substr_examples.jsonl", "w")
    for k, r in enumerate(g.itertuples()):
        top = cats.index(r.stratum)
        fire = z["fire_val"][r.row].astype(int)
        ai = z["ai_val"][r.row].astype(int)
        other = (famc != famc[top]) & (dset != dset[top])
        stats = {"inside": {"human": [int(fire[top] - ai[top]), int(n_docs[top, 0])], "ai": [int(ai[top]), int(n_docs[top, 1])]},
                 "outside": {"human": [int((fire - ai)[other].sum()), int(n_docs[other, 0].sum())], "ai": [int(ai[other].sum()), int(n_docs[other, 1].sum())]}}
        d = idx.docs(r.string)
        d = d[isplit[d] == 1]
        rec = {"k": k, "stratum": r.stratum, "string": r.string, "variants": json.loads(r.variants), "stats": stats, "inside": [], "outside": []}
        for where, mask, n in (("inside", icode[d] == top, N_IN), ("outside", other[icode[d]], N_OUT)):
            for lab in (0, 1):
                pool = d[mask & (ilabel[d] == lab)]
                for dd in rng.sample(list(pool), min(n, len(pool))):
                    t = docs.text.iat[int(orig[dd])]
                    a = t.find(r.string)
                    rec[where].append({"label": "AI" if lab else "human", "dataset": cats[icode[dd]], "text": (t[max(0, a - CTX):a] + "<<" + t[a:a + len(r.string)] + ">>" + t[a + len(r.string):a + len(r.string) + CTX]).replace("\n", "\\n")})
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if k % 500 == 0:
            print("examples", k, flush=True)
    out.close()


def prompt(ex, order):
    st = ex["stats"]
    share = lambda d: f"{100 * d[0] / max(d[1], 1):.1f}% of {d[1]}"
    show = lambda items: "\n".join(f"- [{x['label']}, {x['dataset']}] {x['text']}" for x in items) or "(none)"
    ins, outs = list(ex["inside"]), list(ex["outside"])
    random.Random(order).shuffle(ins)
    random.Random(order + 1).shuffle(outs)
    var = ("Longer or shorter strings that occur in the same documents: " + " | ".join(json.dumps(v) for v in ex["variants"]) + "\n\n") if ex["variants"] else ""
    return (f"{DEFINITION}\n\nThe string {json.dumps(ex['string'])} was found in the dataset and domain \"{ex['stratum']}\". Of the val documents there, it occurs in {share(st['inside']['human'])} human documents and "
            f"{share(st['inside']['ai'])} AI documents. In unrelated datasets and domains it occurs in {share(st['outside']['human'])} human and {share(st['outside']['ai'])} AI documents.\n\n{var}"
            f"Snippets inside {ex['stratum']} (the string is between << >>):\n{show(ins)}\n\nSnippets in other datasets:\n{show(outs)}\n\nIs the occurrence of this string an artifact in the sense defined above? "
            "Answer with JSON only: {\"artifact\": true or false, \"reason\": \"one sentence that quotes the snippets\"}")


def judge():
    from openai import OpenAI
    clients = [OpenAI(base_url=f"http://localhost:{p}/v1", api_key="x", timeout=600) for p in os.environ.get("DS_PORTS", "8000,8001").split(",")]
    exs = [json.loads(line) for line in open(f"{W}/substr_examples.jsonl")]
    raw = f"{W}/substr_tags_raw.jsonl"
    done = {}
    if os.path.exists(raw):
        for line in open(raw):
            r = json.loads(line)
            if r["artifact"] is not None:
                done[(r["k"], r["pass"])] = (r["artifact"], r["reason"])
    log = open(raw, "a")

    def ask(job):
        if job in done:
            return done[job]
        k, p = job
        for _ in range(4):
            try:
                a = clients[(k + p) % len(clients)].chat.completions.create(model="judge", messages=[{"role": "user", "content": prompt(exs[k], p)}], temperature=0, max_tokens=300,
                                                                       extra_body={"chat_template_kwargs": {"enable_thinking": False}}).choices[0].message.content
                j = json.loads(re.search(r"\{.*\}", a, re.S).group(0))
                out = (bool(j["artifact"]), str(j.get("reason", "")))
                log.write(json.dumps({"k": k, "pass": p, "artifact": out[0], "reason": out[1]}, ensure_ascii=False) + "\n")
                log.flush()
                return out
            except Exception:
                continue
        return None, ""

    jobs = [(k, p) for k in range(len(exs)) for p in (0, 1)]
    with ThreadPoolExecutor(48) as pool:
        res = list(pool.map(ask, jobs))
    tag, r0, r1 = [], [], []
    for k in range(len(exs)):
        (a0, x0), (a1, x1) = res[2 * k], res[2 * k + 1]
        tag.append("artifact" if a0 and a1 else "not artifact" if a0 is False and a1 is False else "disagree")
        r0.append(x0)
        r1.append(x1)
    json.dump({"tag": tag, "reason_0": r0, "reason_1": r1}, open(f"{W}/substr_tags.json", "w"), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    print(pd.Series(tag).value_counts().to_string())


if __name__ == "__main__":
    {"examples": examples, "judge": judge}[sys.argv[1]]()
