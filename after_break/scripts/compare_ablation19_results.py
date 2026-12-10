"""Aggregate Ablation 7 + Ablation 19 (bridge, bb_flow, graph_target_flow) metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-root", default=".")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    root = Path(args.pipeline_root).resolve()
    res19 = root / "after_break" / "ablation_19d_atomflow" / "results"
    hydra_ab7 = root / "hydra" / "singlerun" / "ablation_7_energy_cond" / "stage3_flow"

    candidates: list[tuple[str, Path]] = []
    if hydra_ab7.is_dir():
        for d in sorted(hydra_ab7.glob("generated_property_*")):
            if d.is_dir():
                candidates.append((f"Ab7:{d.name}", d))
    for name in (
        "bridge_k5_q200",
        "bb_flow_k5_q200",
        "targeted_pre_flow_k5_q200",
        "graph_target_flow_k5_q200",
        "graph_target_flow_top1_uma_q200",
    ):
        candidates.append((f"Ab19:{name}", res19 / name))

    rows = []
    for label, folder in candidates:
        smact = _read_json(folder / "eval_metrics.json")
        nosmact = _read_json(folder / "eval_metrics_ignore_smact.json")
        extra = (
            _read_json(folder / "graph_target_flow_summary.json")
            or _read_json(folder / "top1_uma_summary.json")
            or _read_json(folder / "bb_flow_summary.json")
            or {}
        )
        if smact is None and nosmact is None and not extra:
            continue
        m = smact or {}
        rows.append(
            {
                "method": label,
                "path": str(folder),
                "n_gen": m.get("n_generated"),
                "valid": m.get("valid"),
                "comp_valid": m.get("comp_valid"),
                "struct_valid": m.get("struct_valid"),
                "valid_ignore_smact": (nosmact or {}).get("valid"),
                "wdist_density": m.get("wdist_density"),
                "wdist_density_ignore_smact": (nosmact or {}).get("wdist_density"),
                "wdist_num_elems": m.get("wdist_num_elems"),
                "cov_recall": m.get("cov_recall"),
                "cov_precision": m.get("cov_precision"),
                "amsd_recall": m.get("amsd_recall"),
                "amsd_precision": m.get("amsd_precision"),
                "non_anchor_graph_cos": extra.get("non_anchor_graph_cos"),
                "mae_uma_nbr_eV": extra.get("mae_uma_nbr_eV"),
                "mae_uma_targeted_pre_flow_eV": extra.get(
                    "mae_uma_targeted_pre_flow_eV"
                ),
                "mae_uma_post_flow_all_k5_eV": extra.get("mae_uma_post_flow_all_k5_eV"),
                "mae_uma_top1_eV": extra.get("mae_uma_top1_eV"),
            }
        )

    header = (
        f"{'Method':38s} | {'Valid':>6s} | {'StrVal':>6s} | {'W1_rho':>7s} | "
        f"{'W1_el':>6s} | {'COV-R':>6s} | {'COV-P':>6s} | {'|E-e|_UMA':>9s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        e_str = (
            f"{r['mae_uma_top1_eV']:.3f}"
            if isinstance(r.get("mae_uma_top1_eV"), (int, float))
            else "   -   "
        )
        print(
            f"{r['method'][:38]:38s} | "
            f"{(r['valid'] or 0.0):6.3f} | "
            f"{(r['struct_valid'] or 0.0):6.3f} | "
            f"{(r['wdist_density'] or 0.0):7.3f} | "
            f"{(r['wdist_num_elems'] or 0.0):6.3f} | "
            f"{(r['cov_recall'] or 0.0):6.3f} | "
            f"{(r['cov_precision'] or 0.0):6.3f} | "
            f"{e_str:>9s}"
        )

    payload = {
        "diagnostics": _read_json(res19 / "crystal_graph_diagnostics.json"),
        "ascent_validation": _read_json(res19 / "ascent_val_report.json"),
        "methods": rows,
    }
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {out_p}")


if __name__ == "__main__":
    main()
