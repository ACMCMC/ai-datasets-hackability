import glob
import json
import os
import pickle
import random
from collections import defaultdict

import pandas as pd
import yaml

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config.yaml")))
RAW = CFG["raw_dir"]
TAG = os.environ.get("TAG", "")  # "" = main corpus; otherwise a held-out document set (see HELDOUT)
SUF = f"_{TAG}" if TAG else ""
SET = os.environ.get("ARTIFACT_SET", "")  # "first": the artifact set of the first judge alone, to compare with the set after the second look; "" = the final set
SETSUF = f"_{SET}" if SET else ""


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def row(text, label, domain, generator):
    return {"text": text, "label": label, "domain": domain, "generator": generator}


def outfox():
    d = f"{RAW}/OUTFOX/data"
    load = lambda p: SafeUnpickler(open(p, "rb")).load()
    for t in load(f"{d}/common/train/train_humans.pkl"):
        yield row(t, 0, "essay", "human")
    for g in ["chatgpt", "text_davinci_003", "flan_t5_xxl"]:
        for t in load(f"{d}/{g}/train/train_lms.pkl"):
            yield row(t, 1, "essay", g)


def detectrl():
    for p in sorted(glob.glob(f"{RAW}/DetectRL/Benchmark/Benchmark_Data/Multi_Domain/*.json")):
        domain = os.path.basename(p).split("multi_domains_")[1].rsplit("_", 1)[0]
        for r in json.load(open(p)):
            yield row(r["text"], int(r["label"] == "llm"), domain, r["llm_type"] if r["label"] == "llm" else "human")


def ghostbuster():
    base = f"{RAW}/ghostbuster-data"
    for domain in ["essay", "wp", "reuter"]:
        for g in ["human", "gpt", "claude"]:
            # the dataset also stores per-token log-probability dumps under logprobs*/ for every class; those are not text
            for p in glob.glob(f"{base}/{domain}/{g}/**/*.txt", recursive=True):
                if "logprobs" not in p and ".ipynb_checkpoints" not in p:
                    yield row(open(p, encoding="utf-8").read(), int(g != "human"), domain, g)


def m4():
    for p in sorted(glob.glob(f"{RAW}/M4/data/*.jsonl")):
        domain = os.path.basename(p).split("_")[0]
        seen = set()
        for line in filter(str.strip, open(p)):
            r = json.loads(line)
            h, m = r.get("human_text"), r.get("machine_text")
            if isinstance(h, str) and h not in seen:
                seen.add(h)
                yield row(h, 0, domain, "human")
            if isinstance(m, str):
                yield row(m, 1, domain, str(r["model"]))


def hc3():
    for p in sorted(glob.glob(f"{RAW}/raw/Hello-SimpleAI__HC3/*.jsonl")):
        domain = os.path.basename(p)[:-6]
        for line in open(p):
            r = json.loads(line)
            for t in r["human_answers"]:
                yield row(t, 0, domain, "human")
            for t in r["chatgpt_answers"]:
                yield row(t, 1, domain, "chatgpt")


def gpt2output():
    for p in sorted(glob.glob(f"{RAW}/raw/gpt2output/*.jsonl")):
        model = os.path.basename(p).split(".")[0]
        for line in open(p):
            yield row(json.loads(line)["text"], int(model != "webtext"), "webtext", model)


def mage():
    for r in pd.read_csv(f"{RAW}/raw/yaful__MAGE/train.csv", dtype=str, keep_default_na=False).itertuples():
        human = r.src.endswith("_human")
        domain, _, gen = (r.src[:-6], "", "human") if human else r.src.partition("_machine_")
        yield row(r.text, int(not human), domain, gen)


def mage_test():
    """MAGE's held-out in-distribution test split (the released MAGE-Longformer was trained on train.csv)."""
    for r in pd.read_csv(f"{RAW}/raw/yaful__MAGE/test.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig").itertuples():
        human = r.src.endswith("_human")
        domain, _, gen = (r.src[:-6], "", "human") if human else r.src.partition("_machine_")
        yield row(r.text, int(not human), domain, gen)


def coling_m4gt():
    for p in sorted(glob.glob(f"{RAW}/raw/Jinyan1__COLING_2025_MGT_en/data/*.parquet")):
        for r in pd.read_parquet(p, filters=[("source", "==", "m4gt")]).itertuples():
            yield row(r.text, int(r.model != "human"), r.sub_source, r.model)


def raid():
    cols = ["model", "attack", "domain", "generation"]
    for ch in pd.read_csv(f"{RAW}/raw/liamdugan__raid/train.csv", usecols=cols, chunksize=200_000, dtype=str, keep_default_na=False):
        for r in ch[ch.attack == "none"].itertuples():
            yield row(r.generation, int(r.model != "human"), r.domain, r.model)


def turingbench():
    for p in sorted(glob.glob(f"{RAW}/raw/turingbench/x/TuringBench/TT_*/train.csv")):
        for r in pd.read_csv(p, dtype=str, keep_default_na=False).itertuples():
            yield row(r.Generation, int(r.label != "human"), "news", r.label)


def mgtbench():
    for domain in ["Essay", "WP", "Reuters"]:
        df = pd.read_csv(f"{RAW}/raw/mgtbench/MGTBench-datasets/{domain}_LLMs.csv", dtype=str, keep_default_na=False)
        for col in df.columns.drop(["id", "prompt"]):
            for t in df[col]:
                yield row(t, int(col != "human"), domain.lower(), col)


def pan24():
    base = f"{RAW}/raw/pan24/x/pan24-generative-authorship-news"
    for p in [f"{base}/human.jsonl"] + sorted(glob.glob(f"{base}/machines/*.jsonl")):
        gen = "human" if p.endswith("human.jsonl") else os.path.basename(p)[:-6]
        for line in filter(str.strip, open(p)):
            yield row(json.loads(line)["text"], int(gen != "human"), "news", gen)


def cheat():
    for r in pd.read_parquet(f"{RAW}/raw/acmc__cheat/data/train-00000-of-00001.parquet", columns=["text", "model", "generated"]).itertuples():
        yield row(r.text, int(r.generated), "abstracts", r.model if r.generated else "human")


def gpabenchmark():
    """Scientific abstracts: task 1 = written from the title, 2 = completed from a partial abstract, 3 = polished; hum.json = the human abstracts, gpt.json = the GPT output."""
    task = {"TASK1": "written", "TASK2": "completed", "TASK3": "polished"}
    for p in sorted(glob.glob(f"{RAW}/raw/julianzy__GPABenchmark/GPABenchmark/*_TASK*/*.json")):
        field, t = os.path.basename(os.path.dirname(p)).split("_")
        label = int(os.path.basename(p) == "gpt.json")
        for text in json.load(open(p)).values():
            yield row(text, label, f"{field.lower()}_{task[t]}", "gpt-3.5" if label else "human")


def beemo():
    """Human text versus the LLM's raw output for the same prompt (the expert-edited and LLM-edited variants are mixed authorship and left out)."""
    for r in pd.read_parquet(f"{RAW}/raw/toloka__beemo/data/train-00000-of-00001.parquet").itertuples():
        domain = r.category.lower().replace(" ", "_")
        yield row(r.human_output, 0, domain, "human")
        yield row(r.model_output, 1, domain, r.model)


def seqxgpt():
    for r in pd.read_parquet(f"{RAW}/raw/TheItCrOw__SeqXGPT/data/train-00000-of-00001.parquet").itertuples():
        yield row(r.text, int(r.label == "ai"), {"SeqXGPT-Bench": "bench", "document-level detection dataset": "document", "OOD sentence-level detection dataset": "ood"}[r.domain], r.agent)


def hart():
    """HART, the generation field of each record: human text versus text generated by an LLM (the rephrased and humanized variants are separate tasks and left out)."""
    for p in sorted(glob.glob(f"{RAW}/raw/hart/*.json")):
        domain = os.path.basename(p).split(".")[0]
        for r in json.load(open(p)):
            human = r["content_source"] == "human"
            yield row(r["generation"], int(not human), domain, "human" if human else r["content_source"].split(":")[-1])


def hc3plus():
    """The semantic-invariant part of HC3 Plus (summarization, translation, paraphrase); its QA files repeat HC3 and its train file mixes both, so only the *_si files are used. label 1 = ChatGPT."""
    for f in ("val_hc3_si", "test_hc3_si"):
        for line in open(f"{RAW}/raw/hc3plus/repo/data/en/{f}.jsonl"):
            r = json.loads(line)
            yield row(r["text"], int(r["label"]), "si", "chatgpt" if r["label"] else "human")


LOADERS = {"outfox": outfox, "detectrl": detectrl, "ghostbuster": ghostbuster, "m4": m4, "hc3": hc3,
           "gpt2output": gpt2output, "mage": mage, "coling_m4gt": coling_m4gt, "raid": raid,
           "turingbench": turingbench, "mgtbench": mgtbench, "pan24": pan24,
           "cheat": cheat, "gpabenchmark": gpabenchmark, "beemo": beemo, "seqxgpt": seqxgpt, "hart": hart, "hc3plus": hc3plus}
HELDOUT = {"mt": mage_test}  # tag -> loader of documents the released detectors were not trained on


def sample(dataset, seed=CFG["seed"], loader=None):
    # reservoir per (domain, label) so streaming loaders never hold a whole dataset in memory
    rng = random.Random(f"{seed}:{dataset}")
    cap, seen, keep = CFG["cap_per_class_stratum"], defaultdict(int), defaultdict(list)
    for r in (loader or LOADERS[dataset])():
        t = r["text"]
        if not isinstance(t, str) or len(t.strip()) < CFG["min_chars"]:
            continue
        key = (r["domain"], r["label"])
        seen[key] += 1
        if len(keep[key]) < cap:
            keep[key].append(r)
        elif (j := rng.randrange(seen[key])) < cap:
            keep[key][j] = r
    rows = [r | {"dataset": dataset, "n_available": seen[(r["domain"], r["label"])]} for v in keep.values() for r in v]
    return pd.DataFrame(rows)


def build(datasets=None, out=None):
    datasets = datasets or list(LOADERS)
    out = out or f"{CFG['work_dir']}/samples.parquet"
    frames = [sample(d) for d in datasets]
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].str.slice(0, CFG["max_chars"])
    dup = df.duplicated(["dataset", "text"], keep="first")
    print(f"dropping {dup.sum()} within-dataset duplicate texts of {len(df)}")
    df = df[~dup].reset_index(drop=True)
    print(f"{df.duplicated('text', keep=False).sum()} rows share their text with another dataset (kept)")
    df.to_parquet(out)
    return df


def build_heldout(tag):
    df = sample(f"heldout_{tag}", loader=HELDOUT[tag]).assign(dataset="mage")  # same strata names as the main corpus
    df["text"] = df["text"].str.slice(0, CFG["max_chars"])
    df = df[~df.duplicated("text")].reset_index(drop=True)
    df.to_parquet(f"{CFG['work_dir']}/samples_{tag}.parquet")
    return df


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--heldout"]:
        print(build_heldout(sys.argv[2]).groupby(["domain", "label"]).size().unstack().to_string())
        sys.exit()
    df = build(sys.argv[1:] or None)
    print(df.groupby(["dataset", "domain", "label"]).size().unstack(fill_value=0).to_string())
