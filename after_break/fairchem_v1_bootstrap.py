"""Load fairchem 1.10 (eSCN) alongside fairchem 2 (UMA) in one process.

The two stacks share the top-level name ``fairchem`` and cannot both sit in
``sys.modules`` at once. This helper:

1. Snapshots whatever ``fairchem*`` is already imported (usually fairchem 2 / UMA).
2. Imports fairchem 1.10 from ``FAIRCHEM1_SITE`` (or the fairchem1 env site-packages).
3. Stashes those module objects under ``fairchem_v1_*`` keys for later use.
4. Restores the original ``fairchem`` so UMA / flow keep working.

Call ``fairchem1_active()`` around eSCN class construction and graph helpers
that still do ``import fairchem``.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_FC1: dict[str, object] | None = None
_FC1_SITE: str | None = None


def _fairchem1_site() -> Path:
    env = os.environ.get("FAIRCHEM1_SITE", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    py = os.environ.get("FAIRCHEM1_PYTHON", "").strip()
    if py:
        # .../bin/python → .../lib/pythonX.Y/site-packages
        root = Path(py).expanduser().resolve().parent.parent
        matches = sorted(root.glob("lib/python*/site-packages"))
        if matches:
            return matches[-1]
    default = Path(
        os.environ.get(
            "FAIRCHEM1_PREFIX",
            str(Path.home() / "~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_fairchem1"),
        )
    ).expanduser()
    matches = sorted(default.glob("lib/python*/site-packages"))
    if not matches:
        raise FileNotFoundError(
            f"fairchem1 site-packages not found under {default}. "
            "Set FAIRCHEM1_SITE or FAIRCHEM1_PYTHON."
        )
    return matches[-1]


def _pop_fairchem() -> dict[str, object]:
    return {
        key: sys.modules.pop(key)
        for key in list(sys.modules)
        if key == "fairchem" or key.startswith("fairchem.")
    }


def ensure_fairchem_v1() -> dict[str, object]:
    """Import fairchem 1.10 once; leave fairchem 2 restored in ``sys.modules``."""
    global _FC1, _FC1_SITE
    if _FC1 is not None:
        return _FC1

    site = _fairchem1_site()
    if not site.is_dir():
        raise FileNotFoundError(f"FAIRCHEM1_SITE missing: {site}")

    saved = _pop_fairchem()
    inserted = False
    site_s = str(site)
    if site_s not in sys.path:
        sys.path.insert(0, site_s)
        inserted = True
    try:
        import fairchem  # noqa: F401
        import fairchem.core.models.escn.escn  # noqa: F401
        import fairchem.core.models.equiformer_v2.equiformer_v2  # noqa: F401
        import fairchem.core.preprocessing  # noqa: F401
        from fairchem.core.common.registry import registry

        assert registry.get_model_class("escn") is not None
        _FC1 = {
            key: mod
            for key, mod in sys.modules.items()
            if key == "fairchem" or key.startswith("fairchem.")
        }
        _FC1_SITE = site_s
        print(f"[fairchem_v1] loaded eSCN stack from {site}", flush=True)
    finally:
        for key in list(sys.modules):
            if key == "fairchem" or key.startswith("fairchem."):
                del sys.modules[key]
        sys.modules.update(saved)
        if inserted and site_s in sys.path:
            # Keep site on path but after the live env so fairchem2 stays default.
            try:
                sys.path.remove(site_s)
            except ValueError:
                pass
            sys.path.append(site_s)
    assert _FC1 is not None
    return _FC1


@contextmanager
def fairchem1_active() -> Iterator[None]:
    """Temporarily make fairchem 1.10 the importable ``fairchem``."""
    fc1 = ensure_fairchem_v1()
    saved = _pop_fairchem()
    sys.modules.update(fc1)
    try:
        yield
    finally:
        for key in list(sys.modules):
            if key == "fairchem" or key.startswith("fairchem."):
                del sys.modules[key]
        sys.modules.update(saved)


def preflight() -> None:
    """Verify both stacks import in one process (JOINT + fairchem1 site)."""
    # fairchem 2 / UMA first (current env)
    from fairchem.core.units.mlip_unit import load_predict_unit  # noqa: F401

    print("[preflight] fairchem2 UMA units OK", flush=True)
    with fairchem1_active():
        from fairchem.core.common.registry import registry

        cls = registry.get_model_class("escn")
        print(f"[preflight] fairchem1 escn OK: {cls}", flush=True)
    # UMA still works after swap
    from fairchem.core.units.mlip_unit import load_predict_unit as _again  # noqa: F401

    print("[preflight] fairchem2 still OK after eSCN swap", flush=True)


if __name__ == "__main__":
    preflight()
