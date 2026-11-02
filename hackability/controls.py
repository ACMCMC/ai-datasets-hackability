import random

from transformers import AutoTokenizer

from hackability.data import CFG
from hackability.embed import cells

F = CFG["focal_tokens"]


def grids(texts):
    """Character spans (c0, c1) of the 16-token cells of each text (the same grid the embedder uses), and each text's token count."""
    tok = AutoTokenizer.from_pretrained(CFG["embedder"])
    out = [[] for _ in texts]
    for i, k, c0, c1, _ in cells(tok, texts, random.Random(0)):
        out[i].append((c0, c1))
    return out, [len(x) for x in tok(list(texts), add_special_tokens=False)["input_ids"]]


def random_cells(grid, deleted, k, rng):
    """Control for deleting k windows of 16 tokens: k cells of the same grid chosen uniformly at random and independently, anywhere in the document (adjacent or not), among the cells that
    do not intersect the artifact deletion `deleted` (a boolean mask over characters), so the control never deletes artifact text. Positions are drawn without looking at the artifact positions.
    Returns (chosen spans, True when k cells were available); a document with too few free cells has no matched control and is excluded from the comparison."""
    free = [j for j, (a, b) in enumerate(grid) if not deleted[a:b].any()]
    take = rng.choice(free, size=min(k, len(free)), replace=False) if free else []
    return [grid[j] for j in take], len(take) >= k
