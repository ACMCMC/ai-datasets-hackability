import argparse
import random

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from hackability.data import CFG

VRAM_TARGET = 0.95


def cells(tok, texts, rng):
    """Non-overlapping F-token windows per doc, at most max_cells (random subset, order kept)."""
    F, S = CFG["focal_tokens"], tok.cls_token_id
    enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    for i, (ids, off) in enumerate(zip(enc["input_ids"], enc["offset_mapping"])):
        idx = list(range(len(ids) // F))
        if len(idx) > CFG["max_cells"]:
            idx = sorted(rng.sample(idx, CFG["max_cells"]))
        for k, c in enumerate(idx):
            yield i, k, off[c * F][0], off[c * F + F - 1][1], [S] + ids[c * F:(c + 1) * F] + [tok.sep_token_id]


@torch.no_grad()
def embed(model, ids, device):
    h = model(input_ids=ids.to(device)).last_hidden_state[:, 1:-1].float().mean(1)
    return torch.nn.functional.normalize(h, dim=-1).half().cpu()


def pick_batch(model, device, length):
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.reset_peak_memory_stats(device)
    probe = 512
    with torch.autocast("cuda", dtype=torch.bfloat16):
        embed(model, torch.ones(probe, length, dtype=torch.long), device)
    base = torch.cuda.memory_allocated(device)
    per = (torch.cuda.max_memory_allocated(device) - base) / probe
    return int((VRAM_TARGET * total - base) / per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--samples", default=f"{CFG['work_dir']}/samples.parquet")
    ap.add_argument("--col", default="text")
    ap.add_argument("--out", default=f"{CFG['work_dir']}/cells")
    a = ap.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.90, device)
    tok = AutoTokenizer.from_pretrained(CFG["embedder"])
    model = AutoModel.from_pretrained(CFG["embedder"], torch_dtype=torch.bfloat16).to(device).eval()
    batch = pick_batch(model, device, CFG["focal_tokens"] + 2)
    print(f"shard {a.shard}: batch {batch}", flush=True)
    df = pd.read_parquet(a.samples, columns=[a.col]).iloc[a.shard::a.nshards]
    rng = random.Random(f"{CFG['seed']}:{a.shard}")
    meta, vecs, buf = [], [], []

    def flush():
        if buf:
            vecs.append(embed(model, torch.tensor(buf), device))
            buf.clear()

    for s in range(0, len(df), 256):
        chunk = df.iloc[s:s + 256]
        for i, k, c0, c1, ids in cells(tok, chunk[a.col].tolist(), rng):
            meta.append((chunk.index[i], k, c0, c1))
            buf.append(ids)
            if len(buf) == batch:
                flush()
        if (s // 256) % 20 == 0:
            print(f"shard {a.shard}: {s}/{len(df)} docs, {len(meta)} cells", flush=True)
    flush()
    out = a.out
    np.save(f"{out}_{a.shard}.npy", torch.cat(vecs).numpy())
    pd.DataFrame(meta, columns=["doc", "cell", "c0", "c1"]).to_parquet(f"{out}_{a.shard}.parquet")


if __name__ == "__main__":
    main()
