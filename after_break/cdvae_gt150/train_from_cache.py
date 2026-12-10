#!/usr/bin/env python3
"""Train original CDVAE on ODAC N>150 from the CrystalNN cache.

Loads ``{split}/{index:06d}.pt`` instead of running CrystalNN again.
Checkpoints go to a fixed Hydra directory so a walltime resubmit continues
from ``last.ckpt``.
"""

from __future__ import annotations

import os
import runpy
import sys
import types
from pathlib import Path


def _patch_distutils() -> None:
    """Lightning imports distutils.version.LooseVersion before anything else.

    On this env ``import distutils`` succeeds and ``distutils.version`` does not.
    """
    os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "local")
    import distutils

    if getattr(getattr(distutils, "version", None), "LooseVersion", None):
        return
    loose = None
    try:
        from setuptools._distutils.version import LooseVersion as loose
    except Exception:
        loose = None
    if loose is None:
        class LooseVersion:
            def __init__(self, value: str) -> None:
                parts = []
                for chunk in str(value).replace("-", ".").split("."):
                    digits = ""
                    for char in chunk:
                        if char.isdigit():
                            digits += char
                        else:
                            break
                    if digits:
                        parts.append(int(digits))
                self.version = tuple(parts)

            def _other(self, other):
                if isinstance(other, LooseVersion):
                    return other.version
                return LooseVersion(other).version

            def __eq__(self, other) -> bool:
                return self.version == self._other(other)

            def __lt__(self, other) -> bool:
                return self.version < self._other(other)

            def __le__(self, other) -> bool:
                return self.version <= self._other(other)

            def __gt__(self, other) -> bool:
                return self.version > self._other(other)

            def __ge__(self, other) -> bool:
                return self.version >= self._other(other)

        loose = LooseVersion
    module = types.ModuleType("distutils.version")
    module.LooseVersion = loose
    module.StrictVersion = loose
    distutils.version = module
    sys.modules["distutils.version"] = module


def _install_cache_loader(cache_dir: Path) -> None:
    import torch
    import cdvae.pl_data.dataset as dataset_mod

    def preprocess(input_file, num_workers, niggli, primitive, graph_method, prop_list):
        del num_workers, niggli, primitive, graph_method, prop_list
        split = Path(input_file).stem
        split_dir = cache_dir / split
        marker = split_dir / "COMPLETE"
        if not marker.is_file():
            raise SystemExit(f"CrystalNN cache is incomplete: {split_dir}")
        n = int(marker.read_text().strip())
        rows = []
        for index in range(n):
            path = split_dir / f"{index:06d}.pt"
            try:
                rows.append(torch.load(path, map_location="cpu", weights_only=False))
            except TypeError:
                rows.append(torch.load(path, map_location="cpu"))
            if index and index % 5000 == 0:
                print(f"loaded {split} {index}/{n}", flush=True)
        print(f"loaded {split} {n}", flush=True)
        return rows

    dataset_mod.preprocess = preprocess


def _patched_run_py(upstream: Path) -> str:
    source = (upstream / "cdvae" / "run.py").read_text()
    old_ckpt = """    ckpts = list(hydra_dir.glob('*.ckpt'))
    if len(ckpts) > 0:
        ckpt_epochs = np.array([int(ckpt.parts[-1].split('-')[0].split('=')[1]) for ckpt in ckpts])
        ckpt = str(ckpts[ckpt_epochs.argsort()[-1]])
        hydra.utils.log.info(f"found checkpoint: {ckpt}")
    else:
        ckpt = None
"""
    new_ckpt = """    last = hydra_dir / "last.ckpt"
    if last.is_file():
        ckpt = str(last)
        hydra.utils.log.info(f"found checkpoint: {ckpt}")
    else:
        ckpts = list(hydra_dir.glob('epoch=*.ckpt'))
        if ckpts:
            def _step(path):
                name = path.name
                if "step=" not in name:
                    return -1
                return int(name.split("step=")[1].split(".")[0].split("-")[0])
            ckpt = str(max(ckpts, key=_step))
            hydra.utils.log.info(f"found checkpoint: {ckpt}")
        else:
            ckpt = None
"""
    old_mc = """            ModelCheckpoint(
                dirpath=Path(HydraConfig.get().run.dir),
                monitor=cfg.train.monitor_metric,
                mode=cfg.train.monitor_metric_mode,
                save_top_k=cfg.train.model_checkpoints.save_top_k,
                verbose=cfg.train.model_checkpoints.verbose,
            )"""
    # PL 1.3.8: no every_n_epochs. The monitored callback stays as upstream; a
    # second unmonitored one writes last.ckpt every 2000 steps, because one epoch
    # (58291 steps at batch 1) does not fit in a 48 h walltime.
    new_mc = """            ModelCheckpoint(
                dirpath=Path(HydraConfig.get().run.dir),
                monitor=cfg.train.monitor_metric,
                mode=cfg.train.monitor_metric_mode,
                save_top_k=cfg.train.model_checkpoints.save_top_k,
                verbose=cfg.train.model_checkpoints.verbose,
            )
        )
        callbacks.append(
            ModelCheckpoint(
                dirpath=Path(HydraConfig.get().run.dir),
                filename="latest-{step}",
                monitor=None,
                save_last=True,
                every_n_train_steps=2000,
            )"""
    if old_ckpt not in source or old_mc not in source:
        raise SystemExit(f"cdvae/run.py at {upstream} does not match the expected checkpoint block")
    return source.replace(old_ckpt, new_ckpt, 1).replace(old_mc, new_mc, 1)


def main() -> None:
    _patch_distutils()
    upstream = Path(os.environ["PROJECT_ROOT"]).resolve()
    cache_dir = Path(os.environ["CDVAE_GRAPH_CACHE"]).resolve()
    for split in ("train", "val", "test"):
        marker = cache_dir / split / "COMPLETE"
        if not marker.is_file():
            raise SystemExit(f"missing {marker}. Finish the cache job before training.")
    sys.path.insert(0, str(upstream))
    os.chdir(upstream / "cdvae")
    _install_cache_loader(cache_dir)
    # Hydra resolves config_path relative to this file, so it must sit beside run.py.
    patched = upstream / "cdvae" / "_run_gt150_from_cache.py"
    patched.write_text(_patched_run_py(upstream))
    sys.argv = ["run.py", *sys.argv[1:]]
    runpy.run_path(str(patched), run_name="__main__")


if __name__ == "__main__":
    main()
