"""Force cdvae/ and diffcsp/ imports to resolve inside this pack only."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent


def _is_under_pack(path: str | Path | None) -> bool:
    if not path:
        return False
    try:
        return Path(path).resolve().is_relative_to(PACK_ROOT.resolve())
    except (ValueError, OSError):
        return False


def _scrub_sys_path() -> None:
    """Drop other trees that expose cdvae/ or diffcsp/ before this pack."""
    pack_s = str(PACK_ROOT.resolve())
    kept: list[str] = []
    for entry in sys.path:
        if entry in ("", pack_s):
            continue
        try:
            ep = Path(entry).resolve()
        except OSError:
            kept.append(entry)
            continue
        if ep == PACK_ROOT.resolve():
            continue
        if (ep / "cdvae").is_dir() and not _is_under_pack(ep / "cdvae"):
            continue
        if (ep / "diffcsp").is_dir() and not _is_under_pack(ep / "diffcsp"):
            continue
        if ep.name in ("cdvae", "diffcsp") and not _is_under_pack(ep):
            continue
        kept.append(entry)
    sys.path[:] = [pack_s, *kept]


def _purge_external_modules() -> None:
    for name in list(sys.modules):
        if not (
            name == "cdvae"
            or name.startswith("cdvae.")
            or name == "diffcsp"
            or name.startswith("diffcsp.")
        ):
            continue
        mod = sys.modules.get(name)
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        if not _is_under_pack(mod_file):
            del sys.modules[name]


def isolate_pack() -> Path:
    os.chdir(PACK_ROOT)
    _scrub_sys_path()
    _purge_external_modules()
    return PACK_ROOT
