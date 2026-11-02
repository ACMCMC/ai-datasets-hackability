"""Cleaning with the regexes the judge wrote for the canonical artifacts of the final artifact set (artifact_regexes.parquet, those with val F >= 0.5), tag rxn: all matches of a stratum's regexes are deleted.
The control deletes the same number of 16-token windows (deleted tokens / 16, at least 1), chosen uniformly at random and independently among the windows that do not touch a deleted span. MAGE documents come
from MAGE's held-out test split (tag mt), because the released detectors were trained on MAGE's train split."""
import difflib

import numpy as np
import pandas as pd
import regex

from hackability.cleaning import delete
from hackability.controls import F, grids, random_cells
from hackability.data import CFG

W = CFG["work_dir"]


def with_controls(d, rng):
    """Add the random-window control to documents whose cleaned text is d.text_clean (d.has_control: a deletion, so a control exists)."""
    d["hit"] = d.text_clean != d.text
    hit_idx = np.flatnonzero(d.hit.to_numpy())
    grid, ntok = grids(d.text.iloc[hit_idx].tolist())
    _, ntok_clean = grids(d.text_clean.iloc[hit_idx].tolist())
    rand, n_rm, n_rr = list(d.text), [0] * len(d), [0] * len(d)
    for q, i in enumerate(hit_idx):
        t, c = d.text.iat[i], d.text_clean.iat[i]
        deleted = np.zeros(len(t), bool)
        for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, t, c, autojunk=False).get_opcodes():
            if tag in ("delete", "replace"):
                deleted[i1:i2] = True
        k = max(1, round((ntok[q] - ntok_clean[q]) / F))
        chosen, ok = random_cells(grid[q], deleted, k, rng) if d.has_control.iat[i] else ([], False)
        rand[i], n_rm[i], n_rr[i] = delete(t, chosen), k, len(chosen)
    d["text_random"], d["n_removed"], d["n_removed_random"] = rand, n_rm, n_rr
    d["doc"] = np.arange(len(d))
    return d


def documents(mt_strata):
    cols = ["text", "label", "stratum"]
    main = pd.read_parquet(f"{W}/eval_sets.parquet", columns=cols)
    mt = pd.read_parquet(f"{W}/eval_sets_mt.parquet", columns=cols)
    return pd.concat([main[~mt_strata(main.stratum)], mt[mt_strata(mt.stratum)]], ignore_index=True)


def found():
    t = pd.read_parquet(f"{W}/artifact_regexes.parquet")
    pats = {}
    for _, r in t[t.has_regex].iterrows():
        try:
            pats.setdefault(r.stratum, []).append(regex.compile(r.pattern, regex.S | regex.M))
        except Exception:
            pass
    d = documents(lambda s: s.str.startswith("mage/"))
    d = d[d.stratum.isin(pats)].reset_index(drop=True)

    def clean_found(s, text):
        spans = [(m.start(), m.end()) for p in pats[s] for m in p.finditer(text) if m.end() > m.start()]
        return delete(text, spans) if spans else text
    d["text_clean"] = [clean_found(s, x) for s, x in zip(d.stratum, d.text)]
    d["has_control"] = True
    return with_controls(d, np.random.default_rng(CFG["seed"])), "rxn"


def main():
    d, tag = found()
    d.to_parquet(f"{W}/eval_sets_{tag}.parquet")
    print(d.groupby("stratum").agg(n=("doc", "size"), changed=("hit", "mean"), ai_frac_changed=("label", lambda s: s[d.loc[s.index, "hit"]].mean())).round(3).to_string())
    print("documents:", len(d), "edited:", int(d.hit.sum()))


if __name__ == "__main__":
    main()
