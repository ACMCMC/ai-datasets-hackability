import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from hackability.cleaning import cell_hits
from hackability.controls import random_cells
from hackability.concepts import strata_of
from hackability.contamination import candidates
from hackability.data import CFG
from hackability.sae import load_cells

W, C = CFG["work_dir"], CFG["cleaning"]
MAX_ROUNDS = 6


def render(text, mask):
    """The text with every deleted run replaced by one space, and for each character of the result its index in the original text (-1 for an inserted space)."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    out, omap, last = [], [], 0
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        out.append(text[last:a] + " ")
        omap += list(range(last, a)) + [-1]
        last = b
    out.append(text[last:])
    omap += list(range(last, len(text)))
    return "".join(out), np.array(omap, int)


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def main(mode):
    """Delete artifact cells, re-encode the edited text, and repeat until no artifact concept fires any more (mode 'own': the concepts of the document's stratum; 'all': every artifact concept).
    The deletions are tracked on the original text so that a control with the same contiguous run lengths can be placed on the original text too."""
    ev = pd.read_parquet(f"{W}/eval_sets.parquet", columns=["doc", "stratum", "label", "text"])
    meta_docs = pd.read_parquet(f"{W}/samples.parquet", columns=["dataset", "domain", "label"])
    st = strata_of(meta_docs)
    cand, _ = candidates(meta_docs, st, pd.read_parquet(f"{W}/autointerp.parquet"))
    cats = list(st.cat.categories)
    code = pd.Categorical(ev.stratum, categories=cats).codes.astype(np.int64)
    texts = ev.text.tolist()
    masks = [np.zeros(len(t), bool) for t in texts]
    active, log = np.arange(len(ev)), []
    kcells, grid = np.zeros(len(ev), int), {}
    for rnd in range(1, MAX_ROUNDS + 1):
        cur = [render(texts[i], masks[i]) for i in active]
        pad = max(0, 16 - len(cur))  # the embedder shards documents over 4 GPUs and needs at least one per shard; padding copies are ignored below
        pd.DataFrame({"text": [c[0] for c in cur] + [cur[0][0]] * pad}).to_parquet(f"{W}/fp_round.parquet")
        subprocess.run(["scripts/embed.sh", "--samples", f"{W}/fp_round.parquet", "--out", f"{W}/fp_cells"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        x, meta = load_cells("fp_cells")
        real = (meta.doc < len(cur)).to_numpy()
        x, meta = x[torch.from_numpy(real)], meta[real].reset_index(drop=True)
        meta["hit"] = cell_hits(cand, code[active], cats, x, meta, own=(mode == "own"))
        meta = meta.sort_values(["doc", "c0"]).reset_index(drop=True)
        if rnd == 1:  # round 1 encodes the original texts: their 16-token cell grid is the one the control draws from
            grid = {int(p): list(zip(g.c0.to_numpy(), g.c1.to_numpy())) for p, g in meta.groupby("doc")}
        changed, newly = [], 0
        hitdocs = meta[meta.hit].doc.unique()
        for p, g in meta[meta.doc.isin(hitdocs)].groupby("doc"):
            c0, c1, hit = g.c0.to_numpy(), g.c1.to_numpy(), g.hit.to_numpy()
            mark = np.zeros(len(g), bool)
            for i in np.flatnonzero(hit):
                mark[max(0, i - C["pad_cells"]):i + C["pad_cells"] + 1] = True
            if not mark.any():
                continue
            omap = cur[p][1]
            gone = np.concatenate([omap[a:b] for a, b in zip(c0[mark], c1[mark])])
            gone = gone[gone >= 0]
            i = active[p]
            before = masks[i].sum()
            masks[i][gone] = True
            kcells[i] += int(mark.sum())
            if masks[i].sum() > before:
                changed.append(i)
                newly += int(masks[i].sum() - before)
        log.append({"round": rnd, "docs_checked": len(active), "docs_with_artifact": len(changed), "chars_deleted": newly})
        print(mode, log[-1], flush=True)
        if not changed:
            break
        active = np.array(changed)
    rng = np.random.default_rng(CFG["seed"])
    rows = []
    for i, t in enumerate(texts):
        m = masks[i]
        chosen, ok = random_cells(grid.get(i, []), m, int(kcells[i]), rng) if kcells[i] else ([], True)
        rm = np.zeros(len(t), bool)
        for a, b in chosen:
            rm[a:b] = True
        rows.append({"hit": bool(m.any()), "text_clean": render(t, m)[0], "text_random": render(t, rm)[0], "n_removed": int(kcells[i]), "n_removed_random": len(chosen),
                     "chars_removed": int(m.sum())})
    out = pd.concat([ev.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out.to_parquet(f"{W}/eval_sets_fp{mode}.parquet")
    pd.DataFrame(log).to_parquet(f"{W}/fixpoint_rounds_{mode}.parquet")
    h = out[out.hit]
    chars = lambda col: h[col].str.replace(r"\s", "", regex=True).str.len()
    left = chars("text_clean") / chars("text")
    print(f"{mode}: edited {len(h)} of {len(out)}; share of text left median {left.median():.3f}; at least 50% left {(left >= .5).mean():.1%}; "
          f"at least 100 characters left {(chars('text_clean') >= 100).mean():.1%}; fewer than 20 left {(chars('text_clean') < 20).mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
