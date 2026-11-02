"""Second look at the SAE concepts that pass the numeric artifact tests (skewed inside one stratum, not generalizing) but were not admitted by the first judge, which only had the concept's own
top snippets and a fixed menu (template, format, content, mixed). Here the judge sees the top snippets next to random snippets of the same stratum, so it can tell what is unusual, and it
looks specifically for traces of how the text was collected, extracted, generated or formatted. Two passes with different random comparison snippets (and shuffled order) give a consistency check;
the previously admitted concepts and non-skewed control concepts go through the identical protocol, so the judge's behavior can be calibrated. A held-out fidelity check (does the description pick
out the concept's test snippets against random snippets of the same stratum) is run for every concept."""
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from openai import OpenAI
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from hackability.concepts import strata_of
from hackability.data import CFG
from hackability.split import load as load_split

W, K = CFG["work_dir"], CFG["contamination"]
FIDELITY = 0.8
PORTS = [int(p) for p in os.environ.get("JUDGE_PORTS", "8000,8001,8002").split(",")]
CLIENTS = [OpenAI(base_url=f"http://localhost:{p}/v1", api_key="x", timeout=600) for p in PORTS]
ARTIFACT = {"scraping", "generation", "formatting", "other-artifact"}
TYPES = ["scraping", "generation", "formatting", "other-artifact", "content", "style", "none"]


def ask(i, prompt, max_tokens, temperature=0.0):
    r = CLIENTS[i % len(CLIENTS)].chat.completions.create(model="judge", messages=[{"role": "user", "content": prompt}], temperature=temperature, max_tokens=max_tokens,
                                                          extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    return r.choices[0].message.content.strip()


def prompt_for(stratum, top, rand):
    a = "\n".join(f"- {t!r}" + (f" (x{n})" if n > 1 else "") for t, n in top)
    b = "\n".join(f"- {t!r}" for t in rand)
    return (f"A text encoder has a feature that fires on certain 16-token snippets from the collection '{stratum}' (dataset/domain), which mixes human-written and AI-generated documents.\n\n"
            f"A) Snippets where the feature fires most strongly (xN: the identical snippet occurs N times):\n{a}\n\n"
            f"B) Random snippets from the same collection, where it does not fire:\n{b}\n\n"
            "Find what is special about A compared with B. Look closely at the exact characters, not only at the meaning. Consider:\n"
            "- scraping: traces of how the text was collected or extracted, such as missing, doubled or misplaced spaces, words glued together or split, hyphenation, stray line breaks, encoding or "
            "unicode errors, HTML/markdown/LaTeX remnants, headers, footers, signatures, boilerplate, truncated or cut-off text, text that is copied from elsewhere;\n"
            "- generation: traces of how a model was prompted or produced the text, such as an echoed prompt or instruction, assistant boilerplate (for example an introduction or sign-off), "
            "a refusal or disclaimer, repeated phrases or loops, a fixed output format;\n"
            "- formatting: a systematic convention in punctuation, quotation marks, dashes, capitalization, numbering, lists or paragraph layout;\n"
            "- other-artifact: any other dataset-specific trace that is not ordinary writing;\n"
            "- content: a topic, named entity or subject matter;\n"
            "- style: ordinary vocabulary, rhetoric or register that people or models naturally use;\n"
            "- none: A shows nothing that B lacks.\n"
            "Do not guess who wrote the snippets. Reply exactly in this form:\n"
            "Observation: <1-3 sentences on what A has that B lacks, quoting exact strings from A>\n"
            "Type: <one of scraping, generation, formatting, other-artifact, content, style, none>\n"
            "Description: <one sentence of at most 35 words for a reader who has not seen the snippets>\n"
            "Confidence: <high, medium or low>")


def parse(r):
    g = lambda k: (re.search(rf"^{k}:\s*(.+?)(?=\n[A-Z][a-z]+:|\Z)", r, re.S | re.M) or [None, ""])[1].strip()
    t = g("Type").lower().split()[0].strip(".,") if g("Type") else "none"
    return {"observation": g("Observation"), "type": t if t in TYPES else "none", "description": g("Description"), "confidence": g("Confidence").lower()[:6]}


def quotes_ok(text, shown):
    blob = "\n".join(shown).lower()
    return all(q.lower() in blob for q in re.findall(r'["`]([^"`]{6,})["`]', text) if "[" not in q and "..." not in q)


def judge(generalizing=False):
    ev = torch.load(f"{W}/evidence.pt", weights_only=False)
    meta = ev["meta"]
    docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "dataset", "domain", "label"])
    texts = docs.text.tolist()
    st = strata_of(docs).astype(str).to_numpy()
    sp = load_split()
    stats = pd.read_parquet(f"{W}/concept_stats.parquet")
    first = pd.read_parquet(f"{W}/autointerp_first.parquet")
    md, m0, m1 = (meta[k].to_numpy() for k in ("doc", "c0", "c1"))
    cell = lambda j: texts[int(md[j])][int(m0[j]):int(m1[j])].replace("\n", "\\n")
    cell_stratum = st[md]
    cell_split = sp[md]
    pool = {}
    for s in np.unique(st):
        pool[(s, 1)] = np.flatnonzero((cell_stratum == s) & (cell_split == 1))
        pool[(s, 2)] = np.flatnonzero((cell_stratum == s) & (cell_split == 2))

    def top_cells(c, split, k=24):
        v, i = ev["V"][c, split].flatten(), ev["I"][c, split].flatten()
        seen, out = {}, []
        for j in v.argsort(descending=True).tolist():
            if v[j] <= 0:
                break
            t = cell(int(i[j]))
            if t in seen:
                out[seen[t]][1] += 1
            else:
                seen[t] = len(out)
                out.append([t, 1])
        return out[:k]

    skew = (first.ai_frac_top - first.base_top).abs()
    num = (first.n_in >= K["min_fire"]) & (skew >= K["min_skew"]) & (first.out_skew_lo <= K["max_out_ratio"] * skew)
    groups = {"dropped": first.index[num & first.kind.isin(["mixed", "content"])], "admitted_first": first.index[num & first.kind.isin(["template", "format"])]}
    rng = np.random.default_rng(0)
    low = first.index[(first.n_in >= K["min_fire"]) & (skew < 0.10)]
    groups["control_unskewed"] = pd.Index(rng.choice(low, 200, replace=False))
    if generalizing:
        groups = {"generalizing": first.index[(first.n_in >= K["min_fire"]) & (skew >= K["min_skew"]) & (first.out_skew_lo > K["max_out_ratio"] * skew)]}
    todo = [(g, int(c)) for g, ix in groups.items() for c in ix]
    print({g: len(ix) for g, ix in groups.items()}, len(todo), flush=True)

    def one(args):
        k, (g, c) = args
        s = first.top_stratum[c]
        top = top_cells(c, 0)
        if len(top) < 3:
            return None
        row = {"concept": c, "group": g, "stratum": s, "n_in": int(first.n_in[c]), "ai_frac": float(first.ai_frac_top[c]), "base": float(first.base_top[c]), "kind_first": first.kind[c], "desc_first": first.description[c]}
        shown_all = []
        for p in (0, 1):
            r = random.Random(1000 * p + c)
            t2 = list(top)
            r.shuffle(t2)
            t2 = t2[:20]
            rand = [cell(int(j)) for j in np.random.default_rng(1000 * p + c).choice(pool[(s, 1)], 14, replace=False)]
            out = parse(ask(k + p, prompt_for(s, t2, rand), 400))
            shown = [t for t, _ in t2]
            out["quotes_ok"] = quotes_ok(out["observation"] + " " + out["description"], shown + rand)
            for key, v in out.items():
                row[f"{key}_{p}"] = v
            shown_all += shown
        row["artifact_0"], row["artifact_1"] = row["type_0"] in ARTIFACT, row["type_1"] in ARTIFACT
        # held-out fidelity: does the first-pass description pick out the concept's test snippets against random snippets of the same stratum
        pos = [t for t, _ in top_cells(c, 1)][:10]
        if len(pos) >= 3 and row["description_0"]:
            neg = [cell(int(j)) for j in np.random.default_rng(c).choice(pool[(s, 2)], len(pos), replace=False)]
            items = [(t, 1) for t in pos] + [(t, 0) for t in neg]
            random.Random(c).shuffle(items)
            pred = [int(ask(k, f"Feature description: {row['description_0']}\n\nSnippet: {t!r}\n\nDoes the snippet match the description? Answer 1 (match) or 0 (no match) only.", 3).startswith("1")) for t, _ in items]
            yv = [l for _, l in items]
            row["fidelity"] = roc_auc_score(yv, pred) if len(set(pred)) > 1 else 0.5
        else:
            row["fidelity"] = np.nan
        row["examples"] = json.dumps([t for t, _ in top[:6]])
        return row

    with ThreadPoolExecutor(96) as ex:
        res = [r for r in ex.map(one, enumerate(todo)) if r]
    out = pd.DataFrame(res)
    out.to_parquet(f"{W}/rejudge{'_generalizing' if generalizing else ''}.parquet")
    pd.set_option("display.width", 220, "display.max_colwidth", 100)
    print(out.groupby("group")[["artifact_0", "artifact_1"]].mean().round(3))
    print(out.groupby("group").type_0.value_counts().to_string())


def gates(o, fidelity=FIDELITY, passes="both", quotes=True):
    """Boolean per judged concept: admitted under a gate setting. The judge must not be unsure in either pass."""
    named = (o.artifact_0 & o.artifact_1) if passes == "both" else (o.artifact_0 | o.artifact_1)
    ok = named & (o.fidelity >= fidelity) & (o.confidence_0 != "low") & (o.confidence_1 != "low")
    return ok & (o.quotes_ok_0 & o.quotes_ok_1) if quotes else ok


def admit():
    first = pd.read_parquet(f"{W}/autointerp_first.parquet")
    o = pd.read_parquet(f"{W}/rejudge.parquet").set_index("concept")
    o["both"] = o.artifact_0 & o.artifact_1
    o["quotes"] = o.quotes_ok_0 & o.quotes_ok_1
    o["sure"] = (o.confidence_0 != "low") & (o.confidence_1 != "low")
    o["admit"] = gates(o)
    new = o.index[(o.group == "dropped") & o.admit]
    second = first.copy()
    second["kind_first"] = first.kind
    second["description_first"] = first.description
    second["source"] = np.where(first.kind.isin(["template", "format"]), "first", "")
    second.loc[new, "source"] = "second"
    second.loc[new, "kind"] = np.where(o.loc[new, "type_0"] == "generation", "template", "format")
    second.loc[new, "description"] = o.loc[new, "description_0"]
    second.loc[new, "fidelity"] = o.loc[new, "fidelity"]
    second.loc[new, "quotes_ok"] = True
    second["second_type"] = o.type_0.reindex(second.index)
    second["second_confirms"] = o.admit.reindex(second.index)
    second.to_parquet(f"{W}/autointerp.parquet")
    o.to_parquet(f"{W}/rejudge_flags.parquet")
    cal = o.groupby("group").agg(n=("both", "size"), artifact_pass0=("artifact_0", "mean"), artifact_pass1=("artifact_1", "mean"), both=("both", "mean"), admit=("admit", "mean"),
                                 fidelity_median=("fidelity", "median"), quotes_ok=("quotes", "mean"))
    cal["kappa_between_passes"] = [cohen_kappa_score(g.artifact_0, g.artifact_1) for _, g in o.groupby("group")]
    cal.to_csv(f"{W}/rejudge_calibration.csv")
    rows = []
    for fid in (0.7, 0.8, 0.9):
        for passes in ("one", "both"):
            for quotes in (False, True):
                a = gates(o, fid, passes, quotes)
                n = {g: int(a[o.group == g].sum()) for g in ("dropped", "control_unskewed", "admitted_first")}
                cr, dr = n["control_unskewed"] / (o.group == "control_unskewed").sum(), n["dropped"] / (o.group == "dropped").sum()
                rows.append({"fidelity": fid, "passes": passes, "quotes": quotes, **n, "control_rate": cr, "dropped_rate": dr, "est_false_share": cr / dr if dr else np.nan})
    pd.DataFrame(rows).to_csv(f"{W}/rejudge_sensitivity.csv", index=False)
    if os.path.exists(f"{W}/rejudge_generalizing.parquet"):
        g = pd.read_parquet(f"{W}/rejudge_generalizing.parquet").set_index("concept")
        g["both"] = g.artifact_0 & g.artifact_1
        g["admit"] = gates(g)
        g.to_parquet(f"{W}/rejudge_generalizing_flags.parquet")
    pd.set_option("display.width", 220)
    print(cal.round(3).to_string())
    print("newly admitted concepts:", len(new), o.loc[new].stratum.str.split("/").str[0].value_counts().to_dict())
    print("admitted overall:", int(second.kind.isin(["template", "format"]).sum()), "first", int((second.source == "first").sum()), "second", int((second.source == "second").sum()))


if __name__ == "__main__":
    {"admit": admit, "generalizing": lambda: judge(True)}.get(sys.argv[1] if sys.argv[1:] else "", judge)()
