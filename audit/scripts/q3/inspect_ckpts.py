"""Read-only inspection of released Flagship checkpoints (ard.pt, lrf.pt)."""
import json
import sys

import torch

R = "/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/release_repo/hiflow-mof/checkpoints"


def summarize(blob, prefix=""):
    for k, v in blob.items():
        if k == "state_dict" or k.endswith("state_dict"):
            n = sum(t.numel() for t in v.values() if hasattr(t, "numel"))
            print(f"{prefix}{k}: {len(v)} tensors, {n:,} params")
            groups = {}
            for kk, t in v.items():
                g = ".".join(kk.split(".")[:2])
                groups[g] = groups.get(g, 0) + t.numel()
            for g, c in sorted(groups.items()):
                print(f"{prefix}    {g}: {c:,}")
        elif isinstance(v, dict):
            print(f"{prefix}{k}: dict keys={list(v.keys())[:20]}")
        elif isinstance(v, (list, tuple)):
            print(f"{prefix}{k}: {type(v).__name__} len={len(v)} head={list(v)[:5]}")
        else:
            s = repr(v)
            print(f"{prefix}{k}: {s[:300]}")


for name in ("ard.pt", "lrf.pt"):
    print("=" * 20, name)
    blob = torch.load(f"{R}/{name}", map_location="cpu", weights_only=False)
    summarize(blob)
    for k in ("goal2", "goal2_bundle", "goal2_meta"):
        if k in blob and isinstance(blob[k], dict):
            print(f"-- nested {k}")
            summarize(blob[k], prefix="   ")
