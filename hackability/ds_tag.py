"""Tags the DetectorScope features as dataset artifacts or not with the local judge (Qwen), under this definition: an artifact is any feature of a text that is induced only by the generation process of the dataset (its prompts, templates,
formatting, collection or extraction, generator settings) and is not representative of the truly underlying distribution of human against AI text. Two sub-commands:
  examples   for every described feature, the snippets the judge sees: where it fires most inside its dominant dataset and domain (human and AI documents of val) and in other datasets (hackability.ds_artifacts' dominant stratum),
             with how often it fires per class there; written to $W/detectorscope/export/ds_examples.jsonl, CPU only
  judge      two passes per feature (the snippets in two orders), a verdict `artifact` or `not artifact` and a reason each; a feature is tagged only when both passes agree, else `disagree`;
             needs the judges of scripts/judges.sh; every finished answer is appended to ds_tags_raw.jsonl and a rerun resumes from it; written to $W/detectorscope/export/ds_tags.parquet
  export     the tags and reasons as ds_tags.json, for the explorer"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hackability.skew import strata_of
from hackability.data import CFG

W = CFG["work_dir"]
D = f"{W}/detectorscope"
LAYERS, HOOK, CTX = [7, 13, 17, 22], {7: 8, 13: 14, 17: 18, 22: 23}, 110
N_IN, N_OUT = 3, 2  # snippets per class inside the dominant stratum, and per class in other datasets

DEFINITION = ("An artifact is any feature of a text that is induced only by the generation process of the dataset (how its documents were prompted, templated, formatted, collected, extracted or post-processed, "
              "or settings of the generator particular to this dataset) and is not representative of the truly underlying distribution of human against AI text. A feature that is not an artifact is one that "
              "would also separate human from AI text, or occur in either, outside this dataset's particular construction: ordinary style, wording, topic or structure.")


def examples(limit=None, rows=None, ctx=CTX, n_in=N_IN, n_out=N_OUT, out=None, extra=False, multi=False, window_tokens=None, random_state=None, dominant=None, other_strata=False):
    """rows: only these features (indices of descriptions.parquet); ctx: characters of context on each side; n_in, n_out: snippets per class inside and outside; out: output path;
    multi: mark every active token inside the window (touching tokens, or separated only by whitespace, as one span) and not only the strongest one; the window is the same and `act` stays the maximum over the document;
    random_state: choose the snippets at random among the firing documents of each side and class (seeded by this value and the feature) instead of the strongest ones;
    window_tokens: with multi, the window is this many tokens on each side of the strongest token instead of ctx characters;
    dominant: the dominant stratum of every feature (default: ds_artifact.json); other_strata: outside is every other stratum, not only the datasets of another domain family;
    extra: also each snippet's dataset code and, per dataset shown, the feature's skew there on val (AI share among the firing documents minus the AI share of the dataset)."""
    import datasets
    from transformers import AutoTokenizer
    desc = pd.read_parquet(f"{D}/descriptions.parquet")
    art = json.load(open(f"{D}/export/ds_artifact.json"))
    samples = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    doc = pd.read_parquet(f"{D}/ours_val_parquet/train.parquet", columns=["doc"]).doc.to_numpy()
    s = samples.iloc[doc].reset_index(drop=True)
    stratum, y, dset = strata_of(s).astype(str).to_numpy(), s.label.to_numpy(), s.dataset.to_numpy()
    fam = {n: f for f, ns in CFG["domain_family"].items() for n in ns}
    family = np.array([fam.get(n, n) for n in stratum])
    csc = []
    for L in LAYERS:
        p = f"{D}/act_val/mmap/layer{L}"
        crow, col, val, shape = (np.load(f"{p}.{k}.npy") for k in ("crow", "col", "val", "shape"))
        csc.append(sp.csr_matrix((val, col, crow), shape=tuple(int(v) for v in shape)).tocsc())
    ds = datasets.load_from_disk(f"{D}/act_val")
    cols = {L: [f"model.layers.{HOOK[L]}_input_sae_acts_post_{k}" for k in ("crow_indices", "col_indices", "values")] for L in LAYERS}
    per_layer = {L: ds.select_columns(cols[L] + ["text"]) for L in LAYERS}
    tok = None
    import glob
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sorted(glob.glob(f"{D}/outputs/ours_*/final_model"))[-1])

    def snippet(L, f, i):
        row = per_layer[L][int(i)]
        crow, col, val = (np.asarray(row[c]).ravel() for c in cols[L])
        pos = np.flatnonzero(col == f)
        t = np.searchsorted(crow, pos, side="right") - 1
        keep = t >= 1  # position 0 is the BOS token
        if not keep.any():
            return None
        pos, t = pos[keep], t[keep]
        k = int(np.argmax(val[pos]))
        text = row["text"]
        off = tok(text, max_length=1024, truncation=True, return_offsets_mapping=True)["offset_mapping"]
        a, b = off[int(t[k])]
        if multi:
            if window_tokens:
                lo, hi = max(1, int(t[k]) - window_tokens), min(len(off) - 1, int(t[k]) + window_tokens)
                w0, w1 = off[lo][0], off[hi][1]
            else:
                w0, w1 = max(0, a - ctx), b + ctx
            spans = sorted((max(x, w0), min(y, w1)) for x, y in (off[int(j)] for j in t) if y > x and x < w1 and y > w0)
            merged = [list(spans[0])]
            for x, y in spans[1:]:
                if x <= merged[-1][1] or not text[merged[-1][1]:x].strip():
                    merged[-1][1] = max(merged[-1][1], y)
                else:
                    merged.append([x, y])
            pieces, cur = [], w0
            for x, y in merged:
                pieces += [text[cur:x], "<<", text[x:y], ">>"]
                cur = y
            return ("".join(pieces) + text[cur:w1]).replace("\n", "\\n"), float(val[pos][k])
        return (text[max(0, a - ctx):a] + "<<" + text[a:b] + ">>" + text[b:b + ctx]).replace("\n", "\\n"), float(val[pos][k])

    fout = open(out or f"{D}/export/ds_examples.jsonl", "w")
    for r, (L, f) in enumerate(zip(desc.layer, desc.feat)):
        if limit and r >= limit:
            break
        if rows is not None and r not in rows:
            continue
        c = csc[LAYERS.index(L)][:, f]
        docs, acts = c.indices, c.data
        dom = (art["stratum"] if dominant is None else dominant)[r]
        inside = stratum[docs] == dom
        dom_ds, dom_fam = dom.split("/")[0], family[np.flatnonzero(stratum == dom)[0]] if (stratum == dom).any() else dom
        outside = (dset[docs] != dom_ds) & (family[docs] != dom_fam)
        pop_in, pop_out = stratum == dom, (dset != dom_ds) & (family != dom_fam)
        if other_strata:
            outside, pop_out = ~inside, ~pop_in

        def rate(sel_pop, sel_fire, lab):
            n = int((sel_pop & (y == lab)).sum())
            return {"n_docs": n, "n_firing": int((sel_fire & (y[docs] == lab)).sum())}

        rec = {"row": r, "layer": int(L), "feature": int(f), "stratum": dom, "inside": [], "outside": [],
               "stats": {"inside": {"human": rate(pop_in, inside, 0), "ai": rate(pop_in, inside, 1)}, "outside": {"human": rate(pop_out, outside, 0), "ai": rate(pop_out, outside, 1)}}}
        for where, mask, n in (("inside", inside, n_in), ("outside", outside, n_out)):
            for lab in (0, 1):
                idx = np.flatnonzero(mask & (y[docs] == lab))
                order = idx[np.argsort(-acts[idx])] if random_state is None else np.random.default_rng([random_state, int(r), lab, where == "inside"]).permutation(idx)
                for j in order[:n]:
                    sn = snippet(L, int(f), docs[j])
                    if sn:
                        rec[where].append({"label": "AI" if lab else "human", "dataset": str(stratum[docs[j]]), "act": round(sn[1], 2), "text": sn[0]})
                        if extra:
                            rec[where][-1]["dset"] = str(dset[docs[j]])
        if extra:
            shown = {x["dset"] for w in ("inside", "outside") for x in rec[w]}
            rec["dataset_skew"] = {d: round(float(y[docs][dset[docs] == d].mean() - y[dset == d].mean()), 3) for d in shown if (dset[docs] == d).any()}
            strata = {x["dataset"] for w in ("inside", "outside") for x in rec[w]}
            rec["stratum_stats"] = {s: [float(y[docs][stratum[docs] == s].mean() - y[stratum == s].mean()), float((stratum[docs] == s).mean())] for s in strata}
            rec["act_mean"], rec["act_std"] = float(acts.mean()), float(acts.std())
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if r % 500 == 0:
            print("examples", r, flush=True)
    fout.close()


def prompt(desc, ex, order):
    st = ex["stats"]
    share = lambda d: f"{100 * d['n_firing'] / max(d['n_docs'], 1):.0f}% of {d['n_docs']}"
    show = lambda items: "\n".join(f"- [{x['label']}, {x['dataset']}] {x['text']}" for x in items) or "(none)"
    ins, outs = list(ex["inside"]), list(ex["outside"])
    random.Random(order).shuffle(ins)
    random.Random(order + 1).shuffle(outs)
    return (f"{DEFINITION}\n\nA feature of a text encoder was found in the dataset and domain \"{ex['stratum']}\". Its description: {desc.get('terse', '')}. Longer: {desc.get('long', '') or 'none given'}\n\n"
            f"In {ex['stratum']} it fires in {share(st['inside']['human'])} human documents and {share(st['inside']['ai'])} AI documents. In unrelated datasets and domains it fires in "
            f"{share(st['outside']['human'])} human and {share(st['outside']['ai'])} AI documents.\n\nStrongest snippets inside {ex['stratum']} (the feature fires on the text between << >>):\n{show(ins)}\n\n"
            f"Strongest snippets in other datasets:\n{show(outs)}\n\nIs this feature an artifact in the sense defined above? Answer with JSON only: "
            "{\"artifact\": true or false, \"reason\": \"one sentence that quotes the snippets\"}")


def judge():
    import os
    import re
    from openai import OpenAI
    clients = [OpenAI(base_url=f"http://localhost:{p}/v1", api_key="x", timeout=600) for p in os.environ.get("DS_PORTS", "8000,8001").split(",")]
    long = {}
    for L in LAYERS:
        for line in open(f"{D}/act_train/layer{L}_qwen_feature_results.jsonl"):
            r = json.loads(line)
            long[(L, int(r["feature_index"]))] = r["description"] if isinstance(r["description"], dict) else {"terse": str(r["description"]), "long": ""}
    exs = [json.loads(l) for l in open(f"{D}/export/ds_examples.jsonl")]

    def ask(job):
        k, p = job
        ex = exs[k]
        for _ in range(4):
            try:
                text = prompt(long[(ex["layer"], ex["feature"])], ex, p)
                a = clients[(k + p) % len(clients)].chat.completions.create(model="judge", messages=[{"role": "user", "content": text}], temperature=0, max_tokens=300,
                                                                       extra_body={"chat_template_kwargs": {"enable_thinking": False}}).choices[0].message.content
                m = re.search(r"\{.*\}", a, re.S)
                j = json.loads(m.group(0))
                return bool(j["artifact"]), str(j.get("reason", ""))
            except Exception:
                continue
        return None, ""

    raw = f"{D}/export/ds_tags_raw.jsonl"  # every finished answer is appended at once, so a killed run resumes where it stopped
    done = {}
    if os.path.exists(raw):
        for line in open(raw):
            r = json.loads(line)
            if r["artifact"] is not None:
                done[(r["k"], r["pass"])] = (r["artifact"], r["reason"])
    log = open(raw, "a")

    def ask_saved(job):
        if job in done:
            return done[job]
        out = ask(job)
        if out[0] is not None:
            log.write(json.dumps({"k": job[0], "pass": job[1], "artifact": out[0], "reason": out[1]}, ensure_ascii=False) + "\n")
            log.flush()
        return out

    jobs = [(k, p) for k in range(len(exs)) for p in (0, 1)]
    with ThreadPoolExecutor(48) as pool:
        res = list(pool.map(ask_saved, jobs))
    rows = []
    for k, ex in enumerate(exs):
        (a0, r0), (a1, r1) = res[2 * k], res[2 * k + 1]
        rows.append({"row": ex["row"], "layer": ex["layer"], "feature": ex["feature"], "artifact_0": a0, "artifact_1": a1, "reason_0": r0, "reason_1": r1,
                     "tag": "artifact" if a0 and a1 else "not artifact" if a0 is False and a1 is False else "disagree"})
    out = pd.DataFrame(rows)
    out.to_parquet(f"{D}/export/ds_tags.parquet")
    print(out.tag.value_counts().to_string())


def export():
    """The tags and the judge's reasons as the explorer reads them, one entry per described feature in the order of ds_features.json."""
    t = pd.read_parquet(f"{D}/export/ds_tags.parquet")
    assert (t.row.to_numpy() == np.arange(len(t))).all()
    json.dump({"tag": t.tag.tolist(), "reason_0": t.reason_0.tolist(), "reason_1": t.reason_1.tolist()}, open(f"{D}/export/ds_tags.json", "w"), separators=(",", ":"), ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    {"examples": lambda: examples(int(sys.argv[2]) if len(sys.argv) > 2 else None), "judge": judge, "export": export}[sys.argv[1]]()
