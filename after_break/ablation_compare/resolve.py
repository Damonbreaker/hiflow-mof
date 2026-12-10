#!/usr/bin/env python3
"""Print a registry value: resolve.py <jobs_root> <id> -> evaluation run directory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry import BY_ID  # noqa: E402

root, aid = sys.argv[1], sys.argv[2]
e = BY_ID[aid]
print(Path(root) / e["tag"] / e["eval_dir"])
