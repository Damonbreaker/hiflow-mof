import os
from pathlib import Path
from typing import Optional

import dotenv
import lightning as pl
from omegaconf import DictConfig, OmegaConf


def get_env(env_name: str, default: Optional[str] = None) -> str:
    """
    Safely read an environment variable.
    Raises errors if it is not defined or it is empty.

    :param env_name: the name of the environment variable
    :param default: the default (optional) value for the environment variable

    :return: the value of the environment variable
    """
    if env_name not in os.environ:
        if default is None:
            raise KeyError(
                f"{env_name} not defined and no default value is present!")
        return default

    env_value: str = os.environ[env_name]
    if not env_value:
        if default is None:
            raise ValueError(
                f"{env_name} has yet to be configured and no default value is present!"
            )
        return default

    return env_value


def load_envs(env_file: Optional[str] = None) -> None:
    """
    Load all the environment variables defined in the `env_file`.
    This is equivalent to `. env_file` in bash.

    If PROJECT_ROOT is already exported (e.g. by PBS), keep it — do not let .env
    point Hydra at a different clone on disk.
    """
    preserved_root = os.environ.get("PROJECT_ROOT")
    dotenv.load_dotenv(dotenv_path=env_file, override=True)
    if preserved_root:
        os.environ["PROJECT_ROOT"] = preserved_root


STATS_KEY: str = "stats"


# Adapted from https://github.com/hobogalaxy/lightning-hydra-template/blob/6bf03035107e12568e3e576e82f83da0f91d6a11/src/utils/template_utils.py#L125
def log_hyperparameters(
    cfg: DictConfig,
    model: pl.LightningModule,
    trainer: pl.Trainer,
) -> None:
    """This method controls which parameters from Hydra config are saved by Lightning loggers.
    Additionally saves:
        - sizes of train, val, test dataset
        - number of trainable model parameters
    Args:
        cfg (DictConfig): [description]
        model (pl.LightningModule): [description]
        trainer (pl.Trainer): [description]
    """
    hparams = OmegaConf.to_container(cfg, resolve=True)

    # save number of model parameters
    hparams[f"{STATS_KEY}/params_total"] = sum(p.numel()
                                               for p in model.parameters())
    hparams[f"{STATS_KEY}/params_trainable"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    hparams[f"{STATS_KEY}/params_not_trainable"] = sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )

    # send hparams to all loggers (wandb may be offline/unconfigured on batch nodes)
    try:
        trainer.logger.log_hyperparams(hparams)
    except Exception as error:  # pragma: no cover - optional W&B on HPC
        import logging

        logging.getLogger(__name__).warning(
            "Skipping hyperparameter logging to experiment logger: %s", error
        )

    # disable logging any more hyperparameters for all loggers
    # (this is just a trick to prevent trainer from logging hparams of model, since we already did that above)
    trainer.logger.log_hyperparams = lambda params: None


def enable_legacy_checkpoint_loading() -> None:
    """PyTorch 2.6+ defaults weights_only=True; PL ckpts embed OmegaConf/typing."""
    try:
        import typing

        import torch
        from omegaconf.base import ContainerMetadata, Metadata, Node, SCMode
        from omegaconf.dictconfig import DictConfig
        from omegaconf.listconfig import ListConfig
        from omegaconf.nodes import AnyNode, ValueNode

        add_safe = getattr(torch.serialization, "add_safe_globals", None)
        if add_safe is not None:
            add_safe(
                [
                    DictConfig,
                    ListConfig,
                    ContainerMetadata,
                    Metadata,
                    Node,
                    SCMode,
                    AnyNode,
                    ValueNode,
                    typing.Any,
                ]
            )

        if getattr(torch.load, "_cf_legacy_ckpt_patch", False):
            return
        _orig_torch_load = torch.load

        def _torch_load_compat(*args, **kwargs):
            kwargs.pop("weights_only", None)
            try:
                return _orig_torch_load(*args, weights_only=False, **kwargs)
            except TypeError as exc:
                if "weights_only" not in str(exc):
                    raise
                return _orig_torch_load(*args, **kwargs)

        _torch_load_compat._cf_legacy_ckpt_patch = True  # type: ignore[attr-defined]
        torch.load = _torch_load_compat  # type: ignore[assignment]
    except Exception:
        pass


def maybe_run_test(trainer: pl.Trainer, datamodule: pl.LightningDataModule) -> None:
    """Run test on best checkpoint; do not fail the job if load/test breaks."""
    import logging

    log = logging.getLogger(__name__)
    log.info("Starting testing!")
    try:
        trainer.test(datamodule=datamodule, ckpt_path="best")
    except Exception as exc:
        log.warning(
            "trainer.test failed (%s); training checkpoints remain in the Hydra run dir.",
            exc,
        )


# Load environment variables
load_envs()

# Set the cwd to the project root
PROJECT_ROOT: Path = Path(get_env("PROJECT_ROOT"))
assert (
    PROJECT_ROOT.exists()
), "You must configure the PROJECT_ROOT environment variable in a .env file!"

enable_legacy_checkpoint_loading()

# os.chdir(PROJECT_ROOT)
