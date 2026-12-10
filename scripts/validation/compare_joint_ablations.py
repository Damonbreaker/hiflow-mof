#!/usr/bin/env python3
"""Compare joint Perov-5 ablation runs: loss curves + reconstruction table.

Reads training metrics from ``pragya/logs/*.log`` or ``run.metrics.log`` in run dirs,
documents per-ablation loss weights, plots epoch curves, and optionally runs
5-point reconstruction for a prediction comparison table.

Example (plots only, local logs)::

  python scripts/validation/compare_joint_ablations.py \\
    --suite conf/ablation_compare/perov5_dng_suite.yaml \\
    --output outputs/ablation_compare/perov5_dng

Example (with reconstruction on PRAGYA after training)::

  python scripts/validation/compare_joint_ablations.py \\
    --suite conf/ablation_compare/perov5_dng_suite.yaml \\
    --pipeline-root "$PWD" \\
    --output outputs/ablation_compare/perov5_dng \\
    --run-recon --device cuda \\
    --uma-embeddings-path "$JOINT_UMA_EMBED_TEST"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

EPOCH_LINE = re.compile(
    r"EPOCH\s+(\d+)\s*\|\s*(TRAIN|VAL)\s*\|\s*(.+)$"
)
METRIC_PAIR = re.compile(r"([\w]+)=([^\s|]+)")


@dataclass
class AblationSpec:
    label: str
    log_name: str
    config_name: str
    expname: str
    weights: dict[str, Any] = field(default_factory=dict)
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    run_dir: Path | None = None


def load_suite(path: Path) -> tuple[list[AblationSpec], dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    specs = [
        AblationSpec(
            label=item["label"],
            log_name=item["log"],
            config_name=item["config"],
            expname=item["expname"],
        )
        for item in raw["ablations"]
    ]
    defaults = raw.get("defaults", {})
    return specs, defaults


def resolve_run_dir(pipeline_root: Path, expname: str) -> Path | None:
    candidates = [
        pipeline_root / "hydra" / "singlerun" / expname,
        pipeline_root / "$PROJECT_ROOT" / "hydra" / "singlerun" / expname,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def load_weights_from_hparams(run_dir: Path) -> dict[str, Any]:
    hparams = run_dir / "hparams.yaml"
    if not hparams.is_file():
        return {}
    raw = yaml.safe_load(hparams.read_text(encoding="utf-8"))
    model = raw.get("model", {})
    flow = model.get("flow", {})
    return {
        "cost_natom": model.get("cost_natom"),
        "cost_lattice": model.get("cost_lattice"),
        "cost_composition": model.get("cost_composition"),
        "beta": model.get("beta"),
        "lambda_flow": model.get("lambda_flow"),
        "type_bridge": model.get("type_bridge", "none"),
        "flow_cost_coord": flow.get("cost_coord"),
        "flow_cost_lattice": flow.get("cost_lattice"),
        "flow_cost_type": flow.get("cost_type"),
        "flow_cost_type_class": flow.get("cost_type_class", 0.0),
        "pred_type": flow.get("decoder", {}).get("pred_type", False),
        "pred_type_class": flow.get("decoder", {}).get("pred_type_class", False),
    }


def _weights_from_yaml_dict(raw: dict[str, Any]) -> dict[str, Any]:
    flow = raw.get("flow", {}) or {}
    decoder = flow.get("decoder", {}) or {}
    out: dict[str, Any] = {}
    for key in (
        "cost_natom",
        "cost_lattice",
        "cost_composition",
        "beta",
        "lambda_flow",
        "type_bridge",
    ):
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    if "cost_coord" in flow and flow["cost_coord"] is not None:
        out["flow_cost_coord"] = flow["cost_coord"]
    if "cost_lattice" in flow and flow["cost_lattice"] is not None:
        out["flow_cost_lattice"] = flow["cost_lattice"]
    if "cost_type" in flow and flow["cost_type"] is not None:
        out["flow_cost_type"] = flow["cost_type"]
    if "cost_type_class" in flow and flow["cost_type_class"] is not None:
        out["flow_cost_type_class"] = flow["cost_type_class"]
    if "pred_type" in decoder:
        out["pred_type"] = decoder["pred_type"]
    if "pred_type_class" in decoder:
        out["pred_type_class"] = decoder["pred_type_class"]
    return out


def load_weights_from_config(
    config_root: Path,
    config_name: str,
    _seen: set[str] | None = None,
) -> dict[str, Any]:
    """Merge Hydra-style defaults chain, then this yaml's overrides."""
    if _seen is None:
        _seen = set()
    ablate_path = config_root / config_name
    key = str(ablate_path.resolve())
    if key in _seen or not ablate_path.is_file():
        return {}
    _seen.add(key)
    raw = yaml.safe_load(ablate_path.read_text(encoding="utf-8"))
    weights: dict[str, Any] = {
        "type_bridge": "none",
        "flow_cost_type": 0.0,
        "flow_cost_type_class": 0.0,
        "pred_type": False,
        "pred_type_class": False,
    }
    for default in raw.get("defaults", []):
        if default == "_self_" or not isinstance(default, str):
            continue
        parent_name = default if default.endswith(".yaml") else f"{default}.yaml"
        parent_weights = load_weights_from_config(config_root, parent_name, _seen)
        weights = {**weights, **parent_weights}
    weights = {**weights, **_weights_from_yaml_dict(raw)}
    return weights


def format_loss_formula(weights: dict[str, Any]) -> str:
    cn = weights.get("cost_natom", 1)
    cl = weights.get("cost_lattice", 10)
    cc = weights.get("cost_composition", 1)
    beta = weights.get("beta", 0.01)
    lam = weights.get("lambda_flow", 1)
    fl = weights.get("flow_cost_lattice", 1)
    fc = weights.get("flow_cost_coord", 10)
    ft = weights.get("flow_cost_type", 0)
    ftc = weights.get("flow_cost_type_class", 0)
    bridge = weights.get("type_bridge", "none")
    parts = [
        f"L = {lam}·L_flow + L_global",
        f"L_global = {cn}·n + {cl}·lattice + {cc}·composition + {beta}·KL",
    ]
    flow_terms = [f"{fl}·flow_lattice", f"{fc}·flow_coord"]
    if ft:
        flow_terms.append(f"{ft}·flow_type")
    if ftc:
        flow_terms.append(f"{ftc}·flow_type_class")
    parts.append(f"L_flow = {' + '.join(flow_terms)}")
    parts.append(f"type_bridge={bridge}, pred_type={weights.get('pred_type')}")
    return " | ".join(parts)


def loss_coefficient_dict(weights: dict[str, Any]) -> dict[str, float]:
    """Map joint/flow loss weights onto the global c1…c9 notation."""
    return {
        "c1": float(weights.get("cost_natom", 1) or 0),
        "c2": float(weights.get("cost_lattice", 10) or 0),
        "c3": float(weights.get("cost_composition", 1) or 0),
        "c4": float(weights.get("beta", 0.01) or 0),
        "c5": float(weights.get("lambda_flow", 1) or 0),
        "c6": float(weights.get("flow_cost_lattice", 1) or 0),
        "c7": float(weights.get("flow_cost_coord", 10) or 0),
        "c8": float(weights.get("flow_cost_type", 0) or 0),
        "c9": float(weights.get("flow_cost_type_class", 0) or 0),
    }


def format_legend_equation(weights: dict[str, Any]) -> str:
    """Legend label: only coefficient assignments (c1=…, c2=…)."""
    coeffs = loss_coefficient_dict(weights)
    # Always show c1–c8; append c9 only when type-CE is used.
    keys = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"]
    if coeffs["c9"] != 0.0:
        keys.append("c9")
    return ", ".join(f"{k}={_fmt_coeff(coeffs[k])}" for k in keys)


def _fmt_coeff(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def parse_metrics_line(line: str) -> dict[str, Any] | None:
    match = EPOCH_LINE.search(line)
    if not match:
        return None
    epoch = int(match.group(1))
    split = match.group(2)
    metrics = {k: float(v) for k, v in METRIC_PAIR.findall(match.group(3))}
    metrics["epoch"] = epoch
    metrics["split"] = split.lower()
    return metrics


def load_metrics_from_file(path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        row = parse_metrics_line(line)
        if row:
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def load_ablation_metrics(
    spec: AblationSpec,
    logs_dir: Path,
    pipeline_root: Path,
) -> pd.DataFrame:
    log_path = logs_dir / spec.log_name
    if log_path.is_file():
        df = load_metrics_from_file(log_path)
        if not df.empty:
            return df
    run_dir = spec.run_dir or resolve_run_dir(pipeline_root, spec.expname)
    if run_dir:
        metrics_log = run_dir / "run.metrics.log"
        if metrics_log.is_file():
            return load_metrics_from_file(metrics_log)
    return pd.DataFrame()


def build_weights_table(specs: list[AblationSpec]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        row = {"label": spec.label, "expname": spec.expname, **spec.weights}
        row["loss_formula"] = format_loss_formula(spec.weights)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_metric_curves(
    specs: list[AblationSpec],
    metric: str,
    out_path: Path,
    title: str,
    description: str,
    splits: tuple[str, ...] = ("train", "val"),
    min_epoch: int = 1,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.tab10.colors
    plotted = False
    for idx, spec in enumerate(specs):
        df = spec.metrics
        if df.empty or metric not in df.columns:
            continue
        color = colors[idx % len(colors)]
        eq = format_legend_equation(spec.weights)
        for split, linestyle in zip(splits, ("-", "--")):
            sub = df[(df["split"] == split) & (df["epoch"] >= min_epoch)].sort_values(
                "epoch"
            )
            if sub.empty:
                continue
            ax.plot(
                sub["epoch"],
                sub[metric],
                linestyle=linestyle,
                color=color,
                label=f"{eq} ({split})",
                linewidth=1.5,
            )
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric)
    ax.set_title(title)
    if min_epoch > 1:
        ax.set_xlim(left=min_epoch)
    ax.grid(True, alpha=0.3)
    ax.legend(
        fontsize=7,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
    )
    fig.text(0.5, 0.01, description, ha="center", fontsize=8, wrap=True)
    fig.tight_layout(rect=[0, 0.04, 0.72, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _jsonable(obj):
    """Convert numpy scalars/arrays to plain Python for json.dumps."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _lattice_string(lengths, angles) -> str:
    lengths = [float(x) for x in lengths]
    angles = [float(x) for x in angles]
    return (
        f"a={lengths[0]:.4f}, b={lengths[1]:.4f}, c={lengths[2]:.4f}; "
        f"α={angles[0]:.1f}, β={angles[1]:.1f}, γ={angles[2]:.1f}"
    )


def _types_string(atom_types) -> str:
    from collections import Counter

    from pymatgen.core.periodic_table import Element

    counts = Counter(int(z) for z in atom_types)
    return "".join(
        f"{Element.from_Z(z).symbol}{c if c > 1 else ''}"
        for z, c in sorted(counts.items())
    )


def run_recon_for_spec(
    spec: AblationSpec,
    indices: list[int],
    data_root: Path,
    device: str,
    uma_embeddings_path: Path | None,
    ode_steps: int,
    out_dir: Path,
) -> list[dict]:
    import torch
    from torch_geometric.data import Batch

    from aligned_pipeline.checkpoints import load_joint_run
    from diffcsp.common.data_utils import lattices_to_params_shape
    from scripts.validation.recon_spotcheck import _load_test_subset, _material_id

    if spec.run_dir is None:
        raise FileNotFoundError(f"No run_dir for {spec.label}")

    from scripts.validation.recon_spotcheck import _attach_scalers

    model, _, ckpt = load_joint_run(spec.run_dir, torch.device(device))
    dataset = _load_test_subset(
        data_root,
        indices,
        str(uma_embeddings_path) if uma_embeddings_path else None,
        backend="joint",
    )
    _attach_scalers(dataset, spec.run_dir, backend="joint")

    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for index in indices:
        data = dataset[index].to(device)
        batch = Batch.from_data_list([data]).to(device)
        final, _, _ = model.reconstruct(batch, ode_steps=ode_steps)
        n = int(final["num_atoms"][0].item())
        lattices = final["lattices"][0].detach().cpu()
        lengths, angles = lattices_to_params_shape(lattices.unsqueeze(0))
        lengths = lengths[0].numpy()
        angles = angles[0].numpy()
        atom_types = final["atom_types"][:n].detach().cpu().numpy()
        row = {
            "label": spec.label,
            "index": index,
            "material_id": _material_id(dataset, index),
            "checkpoint": str(ckpt),
            "n_atoms": n,
            "formula": _types_string(atom_types),
            "atom_types": [int(x) for x in atom_types.tolist()],
            "lattice": _lattice_string(lengths, angles),
            "lengths": [float(x) for x in lengths],
            "angles": [float(x) for x in angles],
        }
        rows.append(row)
    (out_dir / "recon_summary.json").write_text(
        json.dumps(_jsonable(rows), indent=2), encoding="utf-8"
    )
    return rows


def build_prediction_tables(
    gt_rows: list[dict],
    pred_rows: list[dict],
    out_dir: Path,
) -> None:
    pred_df = pd.DataFrame(pred_rows)
    labels = sorted(pred_df["label"].unique().tolist())
    lines = [
        "# Reconstruction comparison (5 test points)\n",
        "Ground-truth columns vs predicted formula / N / lattice / atom types "
        "for each ablation.\n",
    ]
    csv_rows = []

    for field, title in (
        ("formula", "Composition / formula"),
        ("n_atoms", "Atom count N"),
        ("lattice", "Lattice parameters"),
        ("atom_types", "Atom types (atomic numbers)"),
    ):
        lines.append(f"## {title}\n")
        header = ["idx", "material", "GT"] + labels
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for gt in gt_rows:
            idx = gt["index"]
            cells = [
                str(idx),
                str(gt.get("material_id", "")),
                str(gt[field]),
            ]
            for label in labels:
                sub = pred_df[(pred_df["label"] == label) & (pred_df["index"] == idx)]
                if sub.empty:
                    cells.append("—")
                    continue
                pred = sub.iloc[0][field]
                cells.append(str(pred))
                csv_rows.append(
                    {
                        "index": idx,
                        "material_id": gt.get("material_id"),
                        "field": field,
                        "ground_truth": gt[field],
                        "ablation": label,
                        "predicted": pred,
                    }
                )
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    (out_dir / "prediction_table.md").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(out_dir / "prediction_table.csv", index=False)


def collect_ground_truth(
    indices: list[int],
    data_root: Path,
    uma_embeddings_path: Path | None,
    scaler_run_dir: Path | None = None,
) -> list[dict]:
    """Read GT from cached test graphs (no property scaler required).

    Prefer ``cached_data`` so GT extraction works even before a run dir is
    available. If ``scaler_run_dir`` is set, also verify ``__getitem__`` works
    with attached scalers for downstream recon.
    """
    from scripts.validation.recon_spotcheck import (
        _attach_scalers,
        _load_test_subset,
        _material_id,
    )

    dataset = _load_test_subset(
        data_root,
        indices,
        str(uma_embeddings_path) if uma_embeddings_path else None,
        backend="joint",
    )
    if scaler_run_dir is not None:
        _attach_scalers(dataset, scaler_run_dir, backend="joint")

    rows = []
    for index in indices:
        # Read lattice/types from preprocess cache — avoids prop_scaler.
        data_dict = dataset.cached_data[index]
        (
            _frac,
            atom_types,
            lengths,
            angles,
            _edges,
            _to_j,
            num_atoms,
            _lattice_polar,
        ) = data_dict["graph_arrays"]
        atom_types = [int(x) for x in np.asarray(atom_types).reshape(-1).tolist()]
        lengths = [float(x) for x in np.asarray(lengths).reshape(-1).tolist()]
        angles = [float(x) for x in np.asarray(angles).reshape(-1).tolist()]
        rows.append(
            {
                "index": int(index),
                "material_id": (
                    None
                    if _material_id(dataset, index) is None
                    else str(_material_id(dataset, index))
                ),
                "n_atoms": int(num_atoms),
                "formula": _types_string(atom_types),
                "atom_types": atom_types,
                "lattice": _lattice_string(lengths, angles),
                "lengths": lengths,
                "angles": angles,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare joint ablation training runs")
    parser.add_argument(
        "--suite",
        type=Path,
        default=_ROOT / "conf/ablation_compare/perov5_dng_suite.yaml",
    )
    parser.add_argument("--pipeline-root", type=Path, default=_ROOT)
    parser.add_argument("--logs-dir", type=Path, default=_ROOT / "pragya/logs")
    parser.add_argument("--config-dir", type=Path, default=_ROOT / "conf/crystalflow/model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-recon", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument("--uma-embeddings-path", type=Path, default=None)
    parser.add_argument("--indices", type=str, default="")
    parser.add_argument(
        "--labels",
        type=str,
        default="",
        help="Comma-separated ablation labels to keep (default: all in suite)",
    )
    parser.add_argument(
        "--min-epoch",
        type=int,
        default=None,
        help="Start plotting from this epoch (default: suite defaults.min_epoch or 1)",
    )
    args = parser.parse_args()

    specs, defaults = load_suite(args.suite.resolve())
    if args.labels.strip():
        keep = {x.strip() for x in args.labels.split(",") if x.strip()}
        specs = [s for s in specs if s.label in keep]
        if not specs:
            raise SystemExit(f"No ablations matched --labels {keep}")
    min_epoch = (
        args.min_epoch
        if args.min_epoch is not None
        else int(defaults.get("min_epoch", 1))
    )
    indices = (
        [int(x.strip()) for x in args.indices.split(",") if x.strip()]
        if args.indices.strip()
        else list(defaults.get("indices", [0, 100, 500, 1000, 2000]))
    )
    data_root = args.pipeline_root / defaults.get("data_root", "data/perov_5")
    out = args.output.resolve()
    plots_dir = out / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        spec.run_dir = resolve_run_dir(args.pipeline_root, spec.expname)
        if spec.run_dir and (spec.run_dir / "hparams.yaml").is_file():
            spec.weights = load_weights_from_hparams(spec.run_dir)
        else:
            spec.weights = load_weights_from_config(args.config_dir, spec.config_name)
        spec.metrics = load_ablation_metrics(spec, args.logs_dir, args.pipeline_root)
        if spec.metrics.empty:
            print(f"WARNING: no metrics for {spec.label} ({spec.log_name})")

    weights_df = build_weights_table(specs)
    weights_df.to_csv(out / "loss_weights.csv", index=False)
    md_lines = [
        "# Joint ablation loss weights\n",
        "## Global coefficient notation\n",
        "```",
        "L = c5 · L_flow + c1 · L_n + c2 · L_lattice + c3 · L_composition + c4 · L_KL",
        "L_flow = c6 · L_flow_lattice + c7 · L_flow_coord + c8 · L_flow_type + c9 · L_type_CE",
        "```",
        "",
        "| coeff | meaning |",
        "|-------|---------|",
        "| c1 | cost_natom (N head) |",
        "| c2 | cost_lattice (global lattice) |",
        "| c3 | cost_composition |",
        "| c4 | beta (KL) |",
        "| c5 | lambda_flow |",
        "| c6 | flow cost_lattice |",
        "| c7 | flow cost_coord |",
        "| c8 | flow cost_type |",
        "| c9 | flow cost_type_class (type CE) |",
        "",
        "| label | formula |",
        "|-------|---------|",
    ]
    for spec in specs:
        md_lines.append(f"| {spec.label} | {format_loss_formula(spec.weights)} |")
        md_lines.append(f"| {spec.label} (legend) | {format_legend_equation(spec.weights)} |")
    (out / "loss_weights.md").write_text("\n".join(md_lines), encoding="utf-8")

    plot_specs = [
        (
            "loss",
            "total_loss.png",
            "Total loss vs epoch",
            "Logged total = L_global + lambda_flow * L_flow (weighted sum).",
        ),
        (
            "kld_loss",
            "kld_loss.png",
            "KL loss vs epoch (raw, unweighted)",
            "Plotted value is raw KLD; weighted term in total is beta * kld_loss.",
        ),
        (
            "lattice_loss",
            "global_lattice_loss.png",
            "Global lattice loss vs epoch (raw MSE on scaled lattice)",
            "Weighted term: cost_lattice * lattice_loss.",
        ),
        (
            "composition_loss",
            "global_composition_loss.png",
            "Global composition loss vs epoch (raw CE)",
            "Weighted term: cost_composition * composition_loss.",
        ),
        (
            "flow_coord_loss",
            "flow_coord_loss.png",
            "Flow coordinate loss vs epoch (raw MSE)",
            "Weighted term: lambda_flow * flow_cost_coord * flow_coord_loss.",
        ),
        (
            "flow_type_loss",
            "flow_type_loss.png",
            "Flow atom-type velocity loss vs epoch (raw MSE)",
            "Weighted term: lambda_flow * flow_cost_type * flow_type_loss. "
            "Zero when pred_type=false.",
        ),
        (
            "flow_lattice_loss",
            "flow_lattice_loss.png",
            "Flow lattice loss vs epoch (raw MSE)",
            "Weighted term: lambda_flow * flow_cost_lattice * flow_lattice_loss.",
        ),
        (
            "flow_type_class_loss",
            "flow_type_class_loss.png",
            "Flow type classifier CE vs epoch (type_ce ablation)",
            "Weighted term: lambda_flow * flow_cost_type_class * flow_type_class_loss.",
        ),
    ]

    for metric, filename, title, desc in plot_specs:
        if metric == "flow_type_class_loss":
            has_metric = any(
                metric in spec.metrics.columns and spec.metrics[metric].fillna(0).sum() > 0
                for spec in specs
            )
            if not has_metric:
                continue
        epoch_note = f" Epochs ≥ {min_epoch}." if min_epoch > 1 else ""
        plot_metric_curves(
            specs,
            metric,
            plots_dir / filename,
            f"{title} (from epoch {min_epoch})" if min_epoch > 1 else title,
            desc + epoch_note,
            min_epoch=min_epoch,
        )

    # Combined train/val total loss on one figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    colors = plt.cm.tab10.colors
    for idx, spec in enumerate(specs):
        df = spec.metrics
        if df.empty:
            continue
        color = colors[idx % len(colors)]
        eq = format_legend_equation(spec.weights)
        for ax, split in zip(axes, ("train", "val")):
            sub = df[(df["split"] == split) & (df["epoch"] >= min_epoch)].sort_values(
                "epoch"
            )
            if sub.empty:
                continue
            ax.plot(
                sub["epoch"],
                sub["loss"],
                color=color,
                label=eq,
                linewidth=1.5,
            )
            ax.set_title(f"Total loss ({split})")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("loss")
            if min_epoch > 1:
                ax.set_xlim(left=min_epoch)
            ax.grid(True, alpha=0.3)
    axes[1].legend(
        fontsize=6.5,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
    )
    title = "Total weighted loss — DNG type-flow ablations"
    if min_epoch > 1:
        title += f" (epoch ≥ {min_epoch})"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 0.78, 0.95])
    fig.savefig(plots_dir / "total_loss_train_val.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Plotted {len(specs)} ablations from epoch {min_epoch}: "
          + ", ".join(s.label for s in specs))

    if args.run_recon:
        scaler_run = next((s.run_dir for s in specs if s.run_dir is not None), None)
        gt_rows = collect_ground_truth(
            indices,
            data_root,
            args.uma_embeddings_path,
            scaler_run_dir=scaler_run,
        )
        (out / "ground_truth.json").write_text(
            json.dumps(_jsonable(gt_rows), indent=2), encoding="utf-8"
        )
        all_pred = []
        for spec in specs:
            if spec.run_dir is None:
                print(f"SKIP recon {spec.label}: no run dir")
                continue
            print(f"Reconstructing {spec.label} ...")
            rows = run_recon_for_spec(
                spec,
                indices,
                data_root,
                args.device,
                args.uma_embeddings_path,
                args.ode_steps,
                out / "recon" / spec.label,
            )
            all_pred.extend(rows)
        if all_pred:
            build_prediction_tables(gt_rows, all_pred, out)
    else:
        print("Skipping reconstruction (--run-recon not set). Plots and weights only.")

    print(f"Done. Outputs in {out}")


if __name__ == "__main__":
    main()
