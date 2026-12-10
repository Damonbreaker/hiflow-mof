"""CrystalFlow gen metrics for sequential Part B samples.

Same numbers as ``baselines/crystalflow/scripts/compute_metrics.py --tasks gen``
(validity, density W1, num-elements W1, COV with mp20 cutoffs), but:

- Does not require 1000 SMACT-valid samples (ODAC often yields far fewer).
  Wasserstein metrics use ``min(1000, n_valid)`` valid crystals.
- Optional ``--ignore-smact`` (composition validity = True unless ≥8 elements);
  structure validity is unchanged. Useful for MOF-like ODAC compositions.

    python after_break/scripts/compute_gen_metrics.py \\
        --root-path $SEQ_PARTB_RUN_DIR/generated_aggregate \\
        --gt-file data/odac_nle150/test.csv \\
        --crystalflow-root baselines/crystalflow
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from p_tqdm import p_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root-path", required=True, help="Dir with eval_gen.pt")
    parser.add_argument("--gt-file", required=True, help="ODAC test.csv")
    parser.add_argument(
        "--crystalflow-root",
        default=None,
        help="baselines/crystalflow (default: <pipeline>/baselines/crystalflow)",
    )
    parser.add_argument("--eval-model-name", default="mp20", help="COV cutoff set")
    parser.add_argument("--label", default="", help="eval_gen_<label>.pt if set")
    parser.add_argument(
        "--batch-idx",
        default="auto",
        help="CrystalFlow/Part B flat gen: -2; CDVAE stacked gen: 0; auto detects",
    )
    parser.add_argument("--ignore-smact", action="store_true")
    parser.add_argument("--n-samples", type=int, default=1000,
                        help="Cap for W1 sampling among valid preds (default 1000)")
    parser.add_argument(
        "--max-crystals",
        type=int,
        default=0,
        help="Score only the first N generated crystals (0 = all). "
        "Use 1000 on a 2000-structure CDVAE eval_gen.pt.",
    )
    parser.add_argument("-j", "--njobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root_path).resolve()
    cf_root = Path(
        args.crystalflow_root
        or Path(__file__).resolve().parents[2] / "baselines" / "crystalflow"
    ).resolve()
    scripts = cf_root / "scripts"
    if not (scripts / "compute_metrics.py").is_file():
        raise FileNotFoundError(f"CrystalFlow scripts not found under {cf_root}")
    sys.path.insert(0, str(scripts))
    sys.path.insert(0, str(cf_root))

    import compute_metrics as cm  # noqa: E402
    from eval_utils import load_data  # noqa: E402

    gen_name = f"eval_gen_{args.label}.pt" if args.label else "eval_gen.pt"
    gen_path = root / gen_name
    if not gen_path.is_file():
        raise FileNotFoundError(gen_path)

    if args.batch_idx == "auto":
        # CrystalFlow / Part B: frac_coords [N_atoms, 3]
        # CDVAE evaluate.py gen: frac_coords [num_evals, N_atoms, 3]
        ndim = load_data(str(gen_path))["frac_coords"].ndim
        batch_idx = -2 if ndim == 2 else 0
        print(f"auto batch_idx={batch_idx} (frac_coords ndim={ndim})")
    else:
        batch_idx = int(args.batch_idx)

    np.random.seed(args.seed)
    crys_array_list, _ = cm.get_crystal_array_list(str(gen_path), batch_idx=batch_idx)
    n_in_file = len(crys_array_list)
    if args.max_crystals > 0:
        crys_array_list = crys_array_list[: args.max_crystals]
        print(f"scoring first {len(crys_array_list)} of {n_in_file} crystals")

    def make_crystal(x):
        return cm.Crystal(x, ignore_smact=args.ignore_smact)

    print(f"building {len(crys_array_list)} generated crystals "
          f"(ignore_smact={args.ignore_smact}) ...")
    gen_crys = p_map(make_crystal, crys_array_list, num_cpus=args.njobs)
    print(f"building GT from {args.gt_file} ...")
    csv = pd.read_csv(args.gt_file)
    gt_crys = p_map(cm.get_gt_crys_ori, csv["cif"], num_cpus=args.njobs)

    n_comp = int(np.mean([c.comp_valid for c in gen_crys]) * len(gen_crys))
    n_struct = int(np.mean([c.struct_valid for c in gen_crys]) * len(gen_crys))
    valid_crys = [c for c in gen_crys if c.valid]
    n_valid = len(valid_crys)
    print(
        f"validity: comp={n_comp}/{len(gen_crys)}  "
        f"struct={n_struct}/{len(gen_crys)}  "
        f"both={n_valid}/{len(gen_crys)}"
    )

    metrics: dict = {
        "n_generated": len(gen_crys),
        "n_valid": n_valid,
        "n_comp_valid": n_comp,
        "n_struct_valid": n_struct,
        "ignore_smact": bool(args.ignore_smact),
        "eval_model_name": args.eval_model_name,
        "n_in_file": n_in_file,
        "max_crystals": int(args.max_crystals),
    }

    if n_valid == 0:
        metrics.update(
            {
                "comp_valid": float(np.mean([c.comp_valid for c in gen_crys])),
                "struct_valid": float(np.mean([c.struct_valid for c in gen_crys])),
                "valid": 0.0,
            }
        )
        print("WARNING: zero valid crystals; writing validity-only metrics")
    else:
        n_use = min(int(args.n_samples), n_valid)
        if n_use < int(args.n_samples):
            print(
                f"NOTE: using n_samples={n_use} for W1 "
                f"(only {n_valid} valid; paper default is 1000)"
            )
        evaluator = cm.GenEval(
            gen_crys,
            gt_crys,
            n_samples=n_use,
            eval_model_name=args.eval_model_name,
        )
        metrics.update(evaluator.get_metrics())
        metrics["wdist_n_samples"] = n_use

    cap = f"_first{args.max_crystals}" if args.max_crystals > 0 else ""
    if args.label and args.ignore_smact:
        out = root / f"eval_metrics_{args.label}{cap}_ignore_smact.json"
    elif args.label:
        out = root / f"eval_metrics_{args.label}{cap}.json"
    elif args.ignore_smact:
        out = root / f"eval_metrics{cap}_ignore_smact.json"
    else:
        out = root / f"eval_metrics{cap}.json"
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
