import glob
import os

import numpy as np
import pandas as pd
import torch
from sae_lens import JumpReLUTrainingSAE, JumpReLUTrainingSAEConfig, SAETrainer
from sae_lens.config import SAETrainerConfig

from hackability.data import CFG
from hackability.split import load as load_split

S = CFG["sae"]
DEV = torch.device(os.environ.get("HACK_DEVICE", "cuda:0"))


def load_cells(prefix="cells"):
    shards = sorted(glob.glob(f"{CFG['work_dir']}/{prefix}_*.npy"))
    x = torch.from_numpy(np.concatenate([np.load(p) for p in shards]))
    meta = pd.concat([pd.read_parquet(p.replace(".npy", ".parquet")) for p in shards], ignore_index=True)
    return x, meta


def normalizer(x):
    mu, sd = x.float().mean(0), x.float().std(0).clamp_min(1e-6)
    return lambda b: (b.float() - mu) / sd, mu, sd


def main():
    torch.cuda.set_per_process_memory_fraction(0.90, DEV)
    x, meta = load_cells()
    sp = load_split()[meta.doc.to_numpy()]  # the SAE only ever sees train documents; its reconstruction check uses val documents
    train, val = x[torch.from_numpy(sp == 0)].to(DEV), x[torch.from_numpy(sp == 1)][:S["n_val"]].to(DEV)
    norm, mu, sd = normalizer(train)
    bs, gen = S["batch_size"], torch.Generator(device=DEV).manual_seed(CFG["seed"])

    def batches():
        while True:
            yield norm(train[torch.randint(len(train), (bs,), device=DEV, generator=gen)])

    sae_cfg = JumpReLUTrainingSAEConfig(
        d_in=x.shape[1], d_sae=S["m"], device=str(DEV), jumprelu_init_threshold=S["init_threshold"],
        jumprelu_sparsity_loss_mode="quadratic", target_l0=S["target_l0"], l0_coefficient=S["l0_coefficient"],
        l0_warm_up_steps=S["warm_up_steps"], normalize_activations="none")
    sae = JumpReLUTrainingSAE(sae_cfg)
    trainer_cfg = SAETrainerConfig(total_training_samples=S["steps"] * bs, train_batch_size_samples=bs, lr=S["lr"], lr_end=S["lr"],
                                   device=str(DEV), autocast=True)
    SAETrainer(trainer_cfg, sae, batches()).fit()

    with torch.no_grad():
        v = norm(val)
        z = sae.encode(v)
        l0 = (z > 0).float().sum(-1).mean().item()
        ev = 1 - ((sae.decode(z) - v) ** 2).sum().item() / ((v - v.mean(0)) ** 2).sum().item()
    print(f"val L0 {l0:.1f} EV {ev:.3f} dead {(z.max(0).values <= 0).float().mean().item():.3f}")
    if not S["l0_min"] <= l0 <= S["l0_max"] or ev < S["min_ev"]:
        raise SystemExit(f"SAE misses constraints: L0 {l0:.1f} not in [{S['l0_min']}, {S['l0_max']}] or EV {ev:.3f} < {S['min_ev']}")
    sae.save_model(f"{CFG['work_dir']}/sae")
    torch.save({"mu": mu.cpu(), "sd": sd.cpu()}, f"{CFG['work_dir']}/sae/zscore.pt")


if __name__ == "__main__":
    main()
