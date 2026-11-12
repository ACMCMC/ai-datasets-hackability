"""Does the cleaning remove what a detector could exploit? Per dataset, a bag-of-words logistic regression (word 1-2-grams, hashed) is trained on the train documents and scored on the test documents, on the original and on the cleaned text. Cheap and CPU only:
it shows how much of the label is readable from the surface strings of the dataset before and after the removal, not how a neural detector behaves."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from hackability.data import CFG
from hackability.split import load

W = CFG["work_dir"]
CAP = 6000  # train documents per dataset, drawn at random


def auroc(tr, te, y):
    v = HashingVectorizer(ngram_range=(1, 2), n_features=2**20, alternate_sign=False, lowercase=False, token_pattern=r"\S+")
    m = LogisticRegression(max_iter=300, C=1.0).fit(v.transform(tr[0]), tr[1])
    return roc_auc_score(te[1], m.decision_function(v.transform(te[0])))


def main():
    old = pd.read_parquet(f"{W}/samples.parquet", columns=["text", "label", "dataset"])
    new = pd.read_parquet(f"{W}/cleaned/corpus_clean.parquet", columns=["text", "n_removed"])
    sp, rng, rows = load(), np.random.default_rng(CFG["seed"]), []
    for d, idx in old.groupby("dataset").indices.items():
        tr = rng.permutation(idx[sp[idx] == 0])[:CAP]
        te = idx[sp[idx] == 2]
        if old.label.iloc[tr].nunique() < 2 or old.label.iloc[te].nunique() < 2:
            continue
        y_tr, y_te = old.label.iloc[tr].to_numpy(), old.label.iloc[te].to_numpy()
        a = auroc((old.text.iloc[tr], y_tr), (old.text.iloc[te], y_te), None)
        b = auroc((new.text.iloc[tr], y_tr), (new.text.iloc[te], y_te), None)
        rows.append({"dataset": d, "test_docs": len(te), "changed_test": float((new.n_removed.iloc[te] > 0).mean()), "auroc_original": a, "auroc_cleaned": b, "drop": a - b})
        print(rows[-1], flush=True)
    r = pd.DataFrame(rows).round(4)
    r.to_parquet(f"{W}/cleaned/bow_eval.parquet")
    print(r.to_string())


if __name__ == "__main__":
    main()
