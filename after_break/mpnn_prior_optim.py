"""Adam with a separate learning rate for the crystal encoder."""

from __future__ import annotations

import hydra


def encoder_param_groups(module):
    module.crystal_encoder.materialize(next(module.parameters()).device)
    encoder_ids = {id(param) for param in module.crystal_encoder.parameters()}
    encoder = [param for param in module.crystal_encoder.parameters() if param.requires_grad]
    heads = [
        param
        for param in module.parameters()
        if param.requires_grad and id(param) not in encoder_ids
    ]
    if not encoder:
        raise RuntimeError("the crystal encoder has no trainable parameters")
    optimizer = hydra.utils.instantiate(
        module._optim_cfg.optimizer,
        params=[
            {"params": encoder, "lr": float(module.hparams.encoder_lr)},
            {"params": heads, "lr": float(module._optim_cfg.optimizer.lr)},
        ],
        _convert_="partial",
    )
    if not module._optim_cfg.use_lr_scheduler:
        return optimizer
    scheduler = hydra.utils.instantiate(
        module._optim_cfg.lr_scheduler, optimizer=optimizer
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "frequency": 5,
            "monitor": "val_loss",
        },
    }
