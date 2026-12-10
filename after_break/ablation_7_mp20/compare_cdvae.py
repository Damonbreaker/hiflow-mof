"""Print ablation-7 MP-20 generation next to the CDVAE MP-20 reproduction.

``match_rate`` and ``rms_dist`` in the CDVAE file are reconstruction scores.
This generation file does not have them.

    python after_break/ablation_7_mp20/compare_cdvae.py \\
        --ours path/to/eval_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = (
    "n_generated",
    "struct_valid",
    "comp_valid",
    "valid",
    "wdist_density",
    "wdist_num_elems",
    "wdist_prop",
    "cov_recall",
    "cov_precision",
)


def _load(path: Path) -> dict:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} is not a metric object")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ours", required=True)
    parser.add_argument(
        "--cdvae",
        default="baselines/cdvae_paper_reproduction/results/eval_metrics_mp_20.json",
    )
    args = parser.parse_args()
    ours = _load(Path(args.ours))
    cdvae = _load(Path(args.cdvae))
    print(f"{'metric':<22} {'ablation7_mp20':>16} {'cdvae_mp20':>16}")
    for key in KEYS:
        left = ours.get(key)
        right = cdvae.get(key)
        left_s = "" if left is None else f"{float(left):.4f}"
        right_s = "" if right is None else f"{float(right):.4f}"
        print(f"{key:<22} {left_s:>16} {right_s:>16}")
    print(
        "CDVAE struct/comp/coverage/Wasserstein rows are the MP-20 reproduction. "
        "match_rate and rms_dist in that file are reconstruction, not generation. "
        "Ablation 7 starts from a retrieved training crystal, so structure validity "
        "is not the same experiment as CDVAE sampling from noise."
    )


if __name__ == "__main__":
    main()
