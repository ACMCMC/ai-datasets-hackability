import glob
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import regex
from openai import OpenAI

from hackability.concepts import strata_of
from hackability.data import CFG
from hackability.split import load as load_split

W = CFG["work_dir"]
MAXLEN = int(os.environ.get("RX_MAXLEN", 150))  # characters; a pattern that needs more is not expressing one idea (the second pass for the artifacts without a good short pattern allows more)
ROUNDS = int(os.environ.get("RX_ROUNDS", 2))  # revisions after the first attempt (later rounds scored lower than the first attempt)
CLIENTS = [OpenAI(base_url=f"http://localhost:{p}/v1", api_key="x", timeout=3600, max_retries=2) for p in map(int, os.environ.get("RX_PORTS", "8000,8001").split(","))]
MIN_DOCS = 20  # matched documents needed for a skew to count
STOP = 0.9  # stop revising when the pattern is at least this fraction as skewed as the cluster itself (train documents) ...
RECALL = 0.5  # ... and is present in at least this share of the documents where the cluster fires; a pattern that only catches a few documents is not the idea
DOC_CAP = 1000  # documents of the stratum used per split


class Data:
    """Texts of the stratum's val and test documents, and the cells in which the cluster fires (the ground truth the pattern is verified against)."""
    def __init__(self):
        self.docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "dataset", "domain", "label"])
        self.st = strata_of(self.docs).astype(str).to_numpy()
        self.sp = load_split()
        self.hits = pd.read_parquet(f"{W}/rx_hits.parquet")
        self.cl = pd.read_parquet(f"{W}/artifact_clusters.parquet")
        self.meta = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{W}/cells_*.parquet"))], ignore_index=True)
        self.rng = np.random.default_rng(CFG["seed"])

    def docs_of(self, cid, split):
        idx = np.flatnonzero((self.st == self.cl.stratum[cid]) & (self.sp == split))
        return np.sort(np.random.default_rng(CFG["seed"] + split).choice(idx, min(len(idx), DOC_CAP), replace=False))  # the documents are stored by class, so the cap must be a random sample


def evaluate(pat, D, cid, split):
    """Score a pattern the way the artifact itself is defined: by the label skew of the documents it matches in the cluster's stratum (signed toward the cluster's direction, so positive means it
    separates AI from human like the cluster does). The SAE's firing windows are only a secondary check (share of firing documents that are matched). Returns metrics and, for feedback, missed windows and
    matches in documents where the cluster does not fire."""
    try:
        p = regex.compile(pat)
    except Exception as e:
        return None, f"does not compile: {e}", [], []
    idx = D.docs_of(cid, split)
    y = D.docs.label.to_numpy()[idx]
    sign = 1.0 if D.cl.skew_val[cid] > 0 else -1.0
    h = D.hits[(D.hits.cluster == cid) & (D.hits.split == split)]
    byd = {d: g[["c0", "c1"]].to_numpy() for d, g in h.groupby("doc")}
    n_cell = n_cell_hit = 0
    fire, match = np.zeros(len(idx), bool), np.zeros(len(idx), bool)
    missed, outside = [], []
    for k, d in enumerate(idx):
        t = D.docs.text.iat[d]
        try:
            ms = [(m.start(), m.end()) for m in p.finditer(t, timeout=1) if m.end() > m.start()][:60]
        except TimeoutError:
            return None, "timed out (catastrophic backtracking)", [], []
        cells = byd.get(d, np.zeros((0, 2), int))
        fire[k], match[k] = len(cells) > 0, len(ms) > 0
        n_cell += len(cells)
        for c0, c1 in cells:
            ov = [(a, b) for a, b in ms if a < c1 and b > c0]
            n_cell_hit += bool(ov)
            if not ov and len(missed) < 200:
                missed.append((d, c0, c1))
        if ms and not len(cells) and len(outside) < 200:
            outside.append((d, *ms[0]))
    base = float(y.mean())
    ai = float(y[match].mean()) if match.any() else np.nan
    out = match & ~fire
    m = {"n_docs": len(idx), "n_match_docs": int(match.sum()), "match_share": float(match.mean()), "ai_matched": ai, "base": base, "skew": sign * (ai - base) if match.any() else np.nan,
         "n_outside_docs": int(out.sum()), "skew_outside": sign * (float(y[out].mean()) - base) if out.any() else np.nan,
         "doc_recall": float((match & fire).sum() / max(fire.sum(), 1)), "cell_recall": n_cell_hit / max(n_cell, 1)}
    return m, "", missed, outside


def show(D, d, a, b, ctx=25):
    t = D.docs.text.iat[d]
    return repr(t[max(0, a - ctx):a]) + " [[" + repr(t[a:b])[1:-1][:240] + "]] " + repr(t[b:b + ctx])


def examples(D, cid, k=24):
    h = D.hits[(D.hits.cluster == cid) & (D.hits.split == 0)]
    h = h.sample(frac=1, random_state=CFG["seed"])
    out, seen = [], set()
    for _, r in h.iterrows():
        t = D.docs.text.iat[r.doc][r.c0:r.c1]
        key = t[:30]
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= k:
            break
    return out


def negatives(D, cid, k=10):
    idx = D.docs_of(cid, 0)
    hit = set(map(tuple, D.hits[(D.hits.cluster == cid) & (D.hits.split == 0)][["doc", "c0"]].to_numpy()))
    m = D.meta[D.meta.doc.isin(idx)]
    m = m[[(d, c) not in hit for d, c in zip(m.doc, m.c0)]].sample(n=k, random_state=CFG["seed"])
    return [D.docs.text.iat[d][a:b] for d, a, b in zip(m.doc, m.c0, m.c1)]


RULES_TXT = ("Write ONE Python regular expression (the `regex` module; inline flags such as (?i) or (?s) are fine) that expresses the single idea behind these windows, as simply as possible: it is checked on whole "
             "documents of this dataset, where it should be present in many documents of the side named above and rare in the others, and it must work on new documents. Use the shortest pattern that captures the idea: "
             "a few characters or words, a character class, one short bounded wildcard at most. Do not copy passages or lists of examples, do not alternate between example phrasings, and do not try to match every window; "
             "it is better to match the clearest core of the idea than to be long (the pattern must be at most {MAXLEN} characters). Reply with exactly one line: `Pattern: <the pattern>` and nothing else.")


def repair(pat):
    """Mechanical fix for the usual slip of the judge: missing closing parentheses (also after an answer cut off in the middle of an alternative). Returns the pattern and whether it was changed."""
    def ok(q):
        try:
            regex.compile(q)
            return True
        except Exception:
            return False
    if ok(pat):
        return pat, False
    for k in range(1, 6):
        if ok(pat + ")" * k):
            return pat + ")" * k, True
    cut = pat
    while "|" in cut:
        cut = cut[:cut.rindex("|")]
        for k in range(0, 6):
            if ok(cut + ")" * k):
                return cut + ")" * k, True
    return pat, False


THINK = 14000  # tokens the judge may think before the thinking is closed by force; the whole answer stays under 25k
FORCE = "\n\nI have thought long enough and must now give the final answer: one short pattern.\n</think>\n\nPattern: "


def ask(client, messages, temperature=0.6):
    """Thinking mode with a budget: the model thinks for up to THINK tokens; if it has not closed its thinking by then (it tends to loop), the thinking is closed for it and it writes the pattern."""
    kw = dict(model="judge", temperature=temperature, top_p=0.95, extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}})
    room = 32000 - sum(len(m["content"]) for m in messages) // 2
    r1 = client.chat.completions.create(messages=messages, max_tokens=max(1000, min(THINK, room - 3000)), **kw).choices[0]
    text = r1.message.content or ""
    forced = False
    if "</think>" not in text:
        forced = True
        kw["extra_body"] = {**kw["extra_body"], "continue_final_message": True, "add_generation_prompt": False}
        r2 = client.chat.completions.create(messages=messages + [{"role": "assistant", "content": "<think>\n" + text + FORCE}], max_tokens=1500, **kw).choices[0]
        raw, finish = "Pattern: " + (r2.message.content or ""), r2.finish_reason
    else:
        raw, finish = text.split("</think>")[-1].strip(), r1.finish_reason
    m = re.search(r"Pattern:\s*`?(.+?)`?\s*$", raw, re.S | re.M)
    pat = (m.group(1).strip().strip("`") if m else (raw.splitlines() or [""])[-1].strip().strip("`"))
    return pat, raw, finish == "length"


def run(cid, variant, D, client):
    c = D.cl.loc[cid]
    side = "AI" if c.skew_val > 0 else "human"
    pos, neg = examples(D, cid), negatives(D, cid)
    head = f"Windows of text from the {c.stratum} part of an AI-text detection dataset, where a text-encoder feature fires. The feature fires mostly in {side} documents.\n"
    if variant == "after":
        head += f"A reader named the pattern: {c['name']}. {c.description}\n"
    prompt = head + "Windows where it fires (train documents):\n" + "\n".join(f"- {t!r}" for t in pos) + "\n\nWindows of the same dataset where it does not fire:\n" + "\n".join(f"- {t!r}" for t in neg) + "\n\n" + RULES_TXT.replace("{MAXLEN}", str(MAXLEN))
    hist, msgs = [], [{"role": "user", "content": prompt}]
    for rnd in range(ROUNDS + 1):
        pat, raw, trunc = ask(client, msgs)
        pat, repaired = repair(pat)
        if repaired:
            trunc = False
        if len(pat) > MAXLEN or trunc:
            mtr, err, missed, outside = None, f"too long ({len(pat)} characters, limit {MAXLEN}): simplify it" if not trunc else "the answer was cut off: it is far too long", [], []
        else:
            mtr, err, missed, outside = evaluate(pat, D, cid, 0)
        mv, mt = (evaluate(pat, D, cid, 1)[0], evaluate(pat, D, cid, 2)[0]) if mtr else (None, None)
        hist.append({"cluster": cid, "variant": variant, "round": rnd, "pattern": pat, "repaired": repaired, "error": err, **{f"train_{k}": v for k, v in (mtr or {}).items()}, **{f"val_{k}": v for k, v in (mv or {}).items()},
                     **{f"test_{k}": v for k, v in (mt or {}).items()}})
        if mtr and mtr["n_match_docs"] >= MIN_DOCS and mtr["skew"] >= STOP * abs(c.skew_val) and mtr["doc_recall"] >= RECALL:
            break
        fb = f"Your pattern `{pat}` was checked against the dataset's documents.\n"
        if mtr is None:
            fb += f"It failed: {err}.\n"
        else:
            fb += (f"It matches {mtr['n_match_docs']} of {mtr['n_docs']} documents; {mtr['ai_matched']:.0%} of them are AI, against {mtr['base']:.0%} of all documents of the dataset (the feature itself: "
                   f"{c.ai_val:.0%}). It is present in {mtr['doc_recall']:.0%} of the documents where the feature fires.\n")
            if mtr["doc_recall"] < RECALL:
                fb += f"It should be present in at least {RECALL:.0%} of those documents, so it expresses only part of the idea.\n"
            if mtr["n_match_docs"] < MIN_DOCS:
                fb += f"That is too few documents: at least {MIN_DOCS} are needed, so the idea is probably expressed too narrowly.\n"
            if outside:
                sel = [outside[i] for i in np.linspace(0, len(outside) - 1, min(6, len(outside))).astype(int)]
                lab = D.docs.label.to_numpy()
                fb += "Matches in documents where the feature does not fire (the match is in [[ ]]):\n" + "\n".join(f"- [{'AI' if lab[d] else 'human'} document] {show(D, d, a, b)}" for d, a, b in sel) + "\n"
            if missed:
                sel = [missed[i] for i in np.linspace(0, len(missed) - 1, min(6, len(missed))).astype(int)]
                fb += "Windows where the feature fires that it does not match:\n" + "\n".join(f"- {show(D, d, a, b)}" for d, a, b in sel) + "\n"
        msgs += [{"role": "assistant", "content": raw}, {"role": "user", "content": fb + "Write a different, simpler or better pattern in the same format, keeping it short."}]
    return hist


def main():
    D = Data()
    RUNS = os.environ.get("RX_DIR", "rx_runs")
    os.makedirs(f"{W}/{RUNS}", exist_ok=True)
    only = [int(x) for x in os.environ["RX_ONLY"].split(",")] if os.environ.get("RX_ONLY") else list(D.cl.index)
    jobs = [(cid, v) for cid in only for v in ("after", "before")]
    if os.environ.get("RX_REV"):  # a second worker starts from the other end of the list
        jobs = jobs[::-1]
    off = int(os.environ.get("RX_OFFSET", 0))  # a further worker starts in the middle
    jobs = jobs[off:] + jobs[:off]

    def one(j):  # one file per (cluster, variant): a crash or a restart only loses the jobs in flight
        f = f"{W}/{RUNS}/{j[0]}_{j[1]}.json"
        if os.path.exists(f):
            return json.load(open(f))
        try:
            h = run(j[0], j[1], D, CLIENTS[j[0] % len(CLIENTS)])
        except Exception as e:
            print("failed", j, repr(e)[:100], flush=True)
            return []
        json.dump(h, open(f, "w"), default=float)
        print("done", j, flush=True)
        return h
    with ThreadPoolExecutor(int(os.environ.get("RX_JOBS", 40))) as ex:
        res = list(ex.map(one, jobs))
    out = pd.DataFrame([r for h in res for r in h])
    out.to_parquet(f"{W}/rx_patterns_{RUNS}.parquet")
    print(select(out).groupby("variant")[["val_skew", "val_n_match_docs", "test_skew", "test_n_match_docs", "test_doc_recall"]].mean().round(3).to_string())
    print(out.groupby(["variant", "round"])[["val_skew", "test_skew"]].mean().round(3).to_string())


def select(out, by=("cluster", "variant")):
    """Per cluster and variant, the pattern with the largest val skew among those matching at least MIN_DOCS val documents and present in at least RECALL/2 of the documents where the cluster fires (when none
    is, the recall condition is dropped); skews within 0.05 of each other count as equal and the shorter pattern wins."""
    o = out[out.val_skew.notna() & (out.val_n_match_docs >= MIN_DOCS)].copy()
    o["good"] = o.val_doc_recall >= RECALL / 2
    o["q"] = (o.val_skew / 0.05).round()
    o["len"] = o.pattern.str.len()
    return o.sort_values(["good", "q", "len"], ascending=[False, False, True]).groupby(list(by)).head(1)


if __name__ == "__main__":
    main()
