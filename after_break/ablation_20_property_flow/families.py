"""Shim: the canonical module is ``after_break/families.py`` (stdlib only)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from after_break.families import parent_id, variant_kind  # noqa: E402,F401
