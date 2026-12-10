"""Read-only sandbox guard for Ablation 34.

Everything in this directory may READ existing Flagship checkpoints, bridges, caches and the paper, but may only
WRITE under ``ablation_34_crystalflow_joint/`` (or an explicitly given ``--out-dir`` that is itself inside it, or a
``hydra/singlerun/ablation_34_*`` checkpoint directory). ``assert_writable`` is called by every script before it
creates a file; ``snapshot`` / ``verify_unchanged`` hash protected files so a run can prove it did not touch them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
ROOT = AFTER_BREAK.parent

# Paths that must never be written (substring match on the resolved path).
PROTECTED_SUBSTR = (
    "paper/icml2027",
    "/ablation_32_",
    "/ablation_31_",
    "/ablation_30_",
    "ablation_32_abl_",
    "ablation_32_co2_wc_seq_phys",
    "assemble_bridge",
    "uma_scaled_60",
    "seq_phys_cfm.pt",
    "chunk_cfm.pt",
)

# Files whose bytes are hashed before / after a run.
PROTECTED_FILES = (
    AFTER_BREAK / "paper" / "icml2027" / "main.tex",
    AFTER_BREAK / "paper" / "icml2027" / "references.bib",
    AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm" / "seq_net.py",
    AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm" / "seq_flow.py",
    AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm" / "refine_sequential.py",
    AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm" / "train_seq_phys_cfm.py",
    AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm" / "halo.py",
    AFTER_BREAK / "paper_artifacts" / "icml_baselines" / "uma_scaled_60_summary.json",
)


def assert_writable(path: str | Path) -> Path:
    p = Path(path).expanduser()
    p = (p if p.is_absolute() else Path.cwd() / p).resolve()
    s = p.as_posix()
    for bad in PROTECTED_SUBSTR:
        if bad in s:
            raise SystemExit(f"FATAL sandbox: refusing to write protected path {p} (matches {bad!r})")
    inside = HERE in p.parents or p == HERE
    hydra_ok = "/hydra/singlerun/ablation_34_" in s
    if not (inside or hydra_ok):
        raise SystemExit(
            f"FATAL sandbox: {p} is outside ablation_34_crystalflow_joint/ "
            f"(allowed: this directory or hydra/singlerun/ablation_34_*/)"
        )
    return p


def _sha(p: Path) -> str | None:
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def snapshot(extra: tuple[Path, ...] = ()) -> dict[str, str | None]:
    return {str(p): _sha(p) for p in (*PROTECTED_FILES, *extra)}


def verify_unchanged(before: dict[str, str | None]) -> dict:
    after = snapshot(tuple(Path(k) for k in before if Path(k) not in PROTECTED_FILES))
    changed = [k for k in before if before[k] != after.get(k)]
    return {"n_protected": len(before), "n_present": sum(v is not None for v in before.values()), "changed": changed, "ok": not changed}


def write_text(path: str | Path, text: str) -> Path:
    p = assert_writable(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def write_json(path: str | Path, obj) -> Path:
    return write_text(path, json.dumps(obj, indent=2, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))
