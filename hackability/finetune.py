import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from hackability.data import CFG
from hackability.split import load as load_split

W, F = CFG["work_dir"], CFG["finetune"]


def encode(tok, texts, max_len=F["max_len"]):
    """Token ids with the head and the tail of long documents kept, so footers and prompt echoes at either end stay visible."""
    ids = tok(list(texts), add_special_tokens=False, truncation=False)["input_ids"]
    k = max_len - 2
    ids = [x if len(x) <= k else x[:k // 2] + x[-(k - k // 2):] for x in ids]
    return [[tok.cls_token_id] + x + [tok.sep_token_id] for x in ids]


class Data(torch.utils.data.Dataset):
    def __init__(self, ids, y):
        self.ids, self.y = ids, y

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "labels": int(self.y[i])}


def metrics(p):
    z = p.predictions[:, 1] - p.predictions[:, 0]
    return {"auroc": roc_auc_score(p.label_ids, z), "acc": float(((z > 0) == p.label_ids).mean())}


def variant_docs(variant, holdout=""):
    """Train and val documents of the three training variants: the same documents in each, with the text of an edited document replaced by its artifact-removed or random-removed version. A document is dropped
    from all three variants when it is edited and has no matched control or would be empty after cleaning, so the variants differ only in what was deleted."""
    out = []
    for split in (0, 1):
        d = pd.read_parquet(f"{W}/eval_sets_split{split}.parquet", columns=["text", "label", "hit", "text_clean", "text_random", "n_removed", "n_removed_random", "dataset"])
        if holdout:
            d = d[d.dataset != holdout]
        bad = d.hit & ((d.n_removed_random < d.n_removed) | (d.text_clean.str.replace(r"\s", "", regex=True).str.len() < 20))
        d = d[~bad]
        if split == 1:
            d = d.sample(min(F["val_docs"], len(d)), random_state=F["seed"])
        out.append(pd.DataFrame({"text": {"orig": d.text, "clean": d.text_clean, "random": d.text_random}[variant], "label": d.label}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="start from this released classifier (a Hugging Face id) instead of roberta-base")
    ap.add_argument("--tag", default="", help="suffix of the output directory")
    ap.add_argument("--holdout", default="", help="a dataset left out of training and validation (leave-one-dataset-out)")
    ap.add_argument("--variant", default="", help="orig / clean / random: train on the train documents with the artifact evidence (clean) or the matched random windows (random) removed")
    a = ap.parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.is_available():  # every rank is one process on its own GPU; keep VRAM under the 90% budget
        torch.cuda.set_per_process_memory_fraction(0.75, int(os.environ.get("LOCAL_RANK", 0)))
    tok = AutoTokenizer.from_pretrained(a.init or F["model"])
    if a.variant:
        train, val = (Data(encode(tok, d.text), d.label.to_numpy()) for d in variant_docs(a.variant, a.holdout))
    else:
        docs = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "label"])
        sp = load_split()
        tr = np.flatnonzero(sp == 0)  # the model only ever sees train documents
        va = np.random.default_rng(F["seed"]).choice(np.flatnonzero(sp == 1), F["val_docs"], replace=False)  # val chooses the epoch; test is never touched here
        train = Data(encode(tok, docs.text.iloc[tr]), docs.label.iloc[tr].to_numpy())
        val = Data(encode(tok, docs.text.iloc[va]), docs.label.iloc[va].to_numpy())
    model = AutoModelForSequenceClassification.from_pretrained(a.init or F["model"], num_labels=2)
    out = f"{W}/ftv/{a.variant}{'_no_' + a.holdout if a.holdout else ''}{'_' + a.tag if a.tag else ''}/seed{a.seed}" if a.variant else f"{W}/ft/seed{a.seed}"
    args = TrainingArguments(out, per_device_train_batch_size=F["batch"], gradient_accumulation_steps=max(1, 4 // world),  # global batch 128 whatever the number of GPUs
                              per_device_eval_batch_size=64, num_train_epochs=F["epochs"], learning_rate=F["lr"],
                             warmup_steps=0.06, weight_decay=0.01, bf16=True, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                             metric_for_best_model="auroc", save_total_limit=1, seed=a.seed, report_to=[], dataloader_num_workers=2,
                             logging_steps=100)
    t = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    t.train()
    t.save_model(f"{out}/best")
    tok.save_pretrained(f"{out}/best")
    print("val", t.evaluate())


if __name__ == "__main__":
    main()
