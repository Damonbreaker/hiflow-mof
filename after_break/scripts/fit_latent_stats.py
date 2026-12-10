"""Fit a Gaussian to Part A posterior means on the train split.

Writes ``latent_stats.pt`` (mean, cov, chol) into the Part A run dir so
generation can sample z from the aggregate posterior instead of N(0, I):

    python after_break/scripts/fit_latent_stats.py --run-dir <PART_A_RUN_DIR>

Requires the same JOINT_UMA_EMBED_TRAIN / PROJECT_ROOT env as training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import hydra
import torch

from after_break.checkpoints import load_prior_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--jitter", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(
        args.device
        if args.device != "cuda" or torch.cuda.is_available()
        else "cpu"
    )
    run_dir = Path(args.run_dir).resolve()
    model, cfg, checkpoint = load_prior_run(run_dir, device)
    print(f"Part A checkpoint: {checkpoint}")

    cfg.data.datamodule.batch_size.train = args.batch_size
    datamodule = hydra.utils.instantiate(
        cfg.data.datamodule, scaler_path=str(run_dir), _recursive_=False
    )
    datamodule.setup("fit")
    loader = datamodule.train_dataloader(shuffle=False)

    mus = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            _, mu, _ = model.encode(batch)
            mus.append(mu.double().cpu())
    mu = torch.cat(mus, dim=0)
    mean = mu.mean(dim=0)
    centered = mu - mean
    cov = centered.T @ centered / max(mu.shape[0] - 1, 1)
    cov = cov + args.jitter * torch.eye(cov.shape[0], dtype=cov.dtype)
    chol = torch.linalg.cholesky(cov)
    stats = {
        "mean": mean.float(),
        "cov": cov.float(),
        "chol": chol.float(),
        "num_train": int(mu.shape[0]),
        "checkpoint": str(checkpoint),
    }
    out = run_dir / "latent_stats.pt"
    torch.save(stats, out)
    print(
        f"wrote {out}: n={mu.shape[0]}, |mean|={mean.norm():.3f}, "
        f"mean var={torch.diagonal(cov).mean():.4f}"
    )


if __name__ == "__main__":
    main()
