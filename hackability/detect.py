import argparse
import os
import sys

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from hackability.data import CFG, SUF

W = CFG["work_dir"]
DEV = torch.device(os.environ.get("HACK_DEVICE", "cuda:0"))
# (hf id, index of the AI class in the logits, max tokens, batch size)
HF = {
    "openai-roberta-base": ("openai-community/roberta-base-openai-detector", 0, 512, 256),
    "openai-roberta-large": ("openai-community/roberta-large-openai-detector", 0, 512, 32),
    "chatgpt-roberta": ("Hello-SimpleAI/chatgpt-detector-roberta", 1, 512, 64),
    "fakespot-roberta": ("fakespot-ai/roberta-base-ai-text-detection-v1", 1, 512, 64),
    "mage-longformer": ("yaful/MAGE", 0, 1024, 16),
}


def margin(logits, ai):
    """Logit margin of the AI class over the human class. A log-probability saturates at 0 for confident documents and bf16 logits are coarse, so both made many scores tie."""
    z = logits.float()
    return (z[:, ai] - z[:, 1 - ai]).cpu().numpy()


def hf_classifier(name):
    path, ai, max_len, bs = HF[name]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=torch.float32).to(DEV).eval()

    @torch.no_grad()
    def score(texts):
        enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEV)
        return margin(model(**enc).logits, ai)
    return score, bs


def desklib():
    import torch.nn as nn
    from transformers import AutoConfig, PreTrainedModel

    class Desklib(PreTrainedModel):
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)
            self.post_init()

        def forward(self, input_ids, attention_mask):
            h = self.model(input_ids, attention_mask=attention_mask)[0]
            m = attention_mask.unsqueeze(-1).expand(h.size()).float()
            return self.classifier((h * m).sum(1) / m.sum(1).clamp(min=1e-9))[:, 0]

    name = "desklib/ai-text-detector-v1.01"
    tok = AutoTokenizer.from_pretrained(name)
    model = Desklib.from_pretrained(name).to(DEV).eval()

    @torch.no_grad()
    def score(texts):
        enc = tok(texts, truncation=True, max_length=768, padding=True, return_tensors="pt").to(DEV)
        return model(enc["input_ids"], enc["attention_mask"]).float().cpu().numpy()
    return score, 16


def detective():
    """DeTeCtive (Deepfake/MAGE checkpoint): SimCSE-RoBERTa embeddings + kNN against a labelled database. The database is a
    class-balanced sample of MAGE train that excludes every document of our corpora (so no query retrieves itself)."""
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, f"{W}/detectors/DeTeCtive")
    from src.text_embedding import TextEmbeddingModel
    model = TextEmbeddingModel("princeton-nlp/unsup-simcse-roberta-base").to(DEV)
    model.load_state_dict(torch.load(hf_hub_download("heyongxin233/DeTeCtive", "Deepfake_best.pth"), map_location=DEV))
    model = model.to(torch.bfloat16).eval()
    tok = model.tokenizer

    @torch.no_grad()
    def embed(texts):
        enc = tok(texts, return_tensors="pt", max_length=512, padding=True, truncation=True).to(DEV)
        return model({k: v for k, v in enc.items()}).float()

    cache = f"{W}/detective_db.pt"
    if not os.path.exists(cache):
        train = pd.read_csv(f"{CFG['raw_dir']}/raw/yaful__MAGE/train.csv", dtype=str, keep_default_na=False)
        used = set(pd.read_parquet(f"{W}/samples.parquet", columns=["text"]).text) | set(pd.read_parquet(f"{W}/samples_mt.parquet", columns=["text"]).text)
        train = train[~train.text.str.slice(0, CFG["max_chars"]).isin(used)]
        train = train.assign(ai=~train.src.str.endswith("_human"))
        train = train.groupby("ai").sample(CFG["detective"]["db_per_class"], random_state=CFG["seed"]).sort_values("text", key=lambda t: t.str.len())
        vecs = torch.cat([embed(train.text.iloc[i:i + 128].tolist()) for i in tqdm(range(0, len(train), 128), desc="db")])
        torch.save({"emb": vecs.half().cpu(), "ai": torch.tensor(train.ai.to_numpy())}, cache + ".tmp")
        os.replace(cache + ".tmp", cache)
    db = torch.load(cache)
    emb, ai = db["emb"].to(DEV).float(), db["ai"].to(DEV).float()
    K = CFG["detective"]["k"]

    def score(texts):
        sim, idx = (embed(texts) @ emb.T).topk(K, dim=1)
        return ((sim * ai[idx]).sum(1) / sim.sum(1)).cpu().numpy()  # similarity-weighted share of AI neighbours among the K nearest
    return score, 64


def finetuned(name):
    """The RoBERTa fine-tuned on our train split (hackability.finetune); the AI class is index 1, long documents keep head and tail."""
    from hackability.finetune import encode
    path = f"{W}/ftv/{name.split('-')[1]}/seed{name.rsplit('s', 1)[1]}/best" if name.startswith("ftv-") else f"{W}/ft/seed{name.rsplit('s', 1)[1]}/best"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=torch.float32).to(DEV).eval()

    @torch.no_grad()
    def score(texts):
        enc = tok.pad({"input_ids": encode(tok, texts)}, return_tensors="pt").to(DEV)
        return margin(model(**enc).logits, 1)
    return score, 128


def load(name):
    if name.startswith("ft-s") or name.startswith("ftv-"):
        return finetuned(name)
    if name in HF:
        return hf_classifier(name)
    return {"desklib": desklib, "detective": detective}[name]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("detector")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    # several detector processes may share a GPU, so each gets a slice of the 90% VRAM budget
    if DEV.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("VRAM_FRAC", 0.90)), DEV)
    score, bs = load(a.detector)
    d = pd.read_parquet(f"{W}/eval_sets{SUF}.parquet")
    if a.limit:
        d = d.sample(a.limit, random_state=0)
    # score each distinct text once: originals for every doc, cleaned/random variants only for documents that were edited
    jobs = [] if os.environ.get("SKIP_ORIG") else [(i, "orig", t) for i, t in zip(d.doc, d.text)]  # SKIP_ORIG: the originals were scored on the main set
    h = d[d.hit]
    jobs += [(i, "clean", t) for i, t in zip(h.doc, h.text_clean)] + [(i, "random", t) for i, t in zip(h.doc, h.text_random)]
    jobs = sorted(jobs, key=lambda j: len(j[2]))[a.shard::a.nshards]
    res = []
    for s in tqdm(range(0, len(jobs), bs), desc=a.detector, mininterval=30):
        b = jobs[s:s + bs]
        res += list(zip([j[0] for j in b], [j[1] for j in b], score([j[2] for j in b])))
    pd.DataFrame(res, columns=["doc", "cond", "score"]).to_parquet(f"{W}/scores{SUF}/{a.detector}_{a.shard}.parquet")


if __name__ == "__main__":
    main()
