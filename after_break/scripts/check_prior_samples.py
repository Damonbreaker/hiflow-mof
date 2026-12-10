"""Compare Part A prior samples against the training set (N, lattice, composition).

Samples z from ``latent_stats.pt`` (the generation prior), decodes the global
heads exactly as generation does, and reports how far the sampled atom count,
volume per atom, angles and composition are from the train split. Also reports
posterior (encoded val) atom-count accuracy for reference.

    python after_break/scripts/check_prior_samples.py --run-dir <PART_A_RUN_DIR>

Writes ``prior_sample_check.json`` (+ ``prior_sample_check.png`` if matplotlib
is available) into the run dir. Requires the same JOINT_UMA_EMBED_* /
PROJECT_ROOT env as training.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F

from after_break.checkpoints import load_prior_run
from after_break.seq_prior import METAL_INDICES, NONMETALS
from aligned_pipeline.composition import _largest_remainder_counts
from aligned_pipeline.lattice_bridge import scaled_global_lattice_to_physical
from cdvae.pl_modules.n_predict import bitwise_predict
from cdvae.pl_modules.n_predict.integer_n_distributions import bits_to_int

METALS = METAL_INDICES.tolist()
SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I "
    "Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt "
    "Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm"
).split()


def cell_volume(lengths: np.ndarray, angles: np.ndarray) -> np.ndarray:
    cos = np.cos(np.radians(angles))
    det = (
        1.0
        - (cos**2).sum(axis=1)
        + 2.0 * cos[:, 0] * cos[:, 1] * cos[:, 2]
    )
    return lengths.prod(axis=1) * np.sqrt(np.clip(det, 0.0, None))


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    grid = np.linspace(0.0, 1.0, 2001)
    return float(np.abs(np.quantile(a, grid) - np.quantile(b, grid)).mean())


def summary(x: np.ndarray) -> dict[str, float]:
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "q05": float(q[0]),
        "q25": float(q[1]),
        "median": float(q[2]),
        "q75": float(q[3]),
        "q95": float(q[4]),
    }


def histogram_tv(a: np.ndarray, b: np.ndarray, lo: int, hi: int) -> float:
    bins = np.arange(lo, hi + 2) - 0.5
    pa = np.histogram(a, bins=bins)[0] / max(len(a), 1)
    pb = np.histogram(b, bins=bins)[0] / max(len(b), 1)
    return float(0.5 * np.abs(pa - pb).sum())


def composition_stats(counts: list[np.ndarray]) -> dict[str, np.ndarray]:
    counts_arr = np.stack(counts)
    n = counts_arr.sum(axis=1)
    metal_mask = np.array([z + 1 not in NONMETALS for z in range(100)])
    return {
        "counts": counts_arr,
        "n_elements": (counts_arr > 0).sum(axis=1),
        "h_fraction": counts_arr[:, 0] / n,
        "metal_fraction": counts_arr[:, metal_mask].sum(axis=1) / n,
        "has_metal": counts_arr[:, metal_mask].sum(axis=1) > 0,
        "has_carbon": counts_arr[:, 5] > 0,
    }


def reduced_formula(counts: np.ndarray) -> tuple[tuple[int, int], ...]:
    nz = np.nonzero(counts)[0]
    g = int(np.gcd.reduce(counts[nz])) if len(nz) else 1
    return tuple((int(z), int(counts[z] // g)) for z in nz)


@torch.no_grad()
def reference_split(model, loader, device):
    """True N / lattice / composition plus posterior (z = mu) head outputs."""
    n_true, lengths, angles, counts = [], [], [], []
    n_post, comp_logits = [], []
    for batch in loader:
        batch = batch.to(device)
        _, mu, _ = model.encode(batch)
        out = model.heads(mu)
        n_post.append(model.predict_num_atoms_from_out(out).cpu())
        comp_logits.append(out["composition_logits"].float().cpu())
        n_true.append(batch.num_atoms.cpu())
        lengths.append(batch.lengths.cpu())
        angles.append(batch.angles.cpu())
        types = (batch.atom_types.long() - 1).clamp(0, 99).cpu()
        offset = 0
        for n_t in batch.num_atoms.cpu():
            n = int(n_t)
            counts.append(torch.bincount(types[offset : offset + n], minlength=100).numpy())
            offset += n
    return {
        "n": torch.cat(n_true).numpy(),
        "n_posterior": torch.cat(n_post).numpy(),
        "composition_logits": torch.cat(comp_logits),
        "lengths": torch.cat(lengths).numpy(),
        "angles": torch.cat(angles).numpy(),
        "counts": counts,
    }


@torch.no_grad()
def sample_prior(model, latent_stats, num_samples: int, chunk: int):
    """Decode prior samples with the model's decoders, plus legacy variants."""
    n_used, n_exp, n_hard, lengths, angles, counts, legacy_counts, logits = (
        [], [], [], [], [], [], [], []
    )
    hp = model.hparams
    for start in range(0, num_samples, chunk):
        z = model.sample_latent(min(chunk, num_samples - start), latent_stats)
        out = model.heads(z)
        n = model.predict_num_atoms_from_out(out)
        n_used.append(n.cpu())
        if bool(hp.get("n_hierarchy", False)):
            # Legacy flat bit-decodes are not comparable; mirror model decode.
            n_exp.append(n.cpu())
            n_hard.append(n.cpu())
        else:
            n_exp.append(
                bitwise_predict(out["n_logits"], hp.n_min, hp.n_max).long().cpu()
            )
            n_hard.append(
                bits_to_int(out["n_logits"].sigmoid(), hp.n_min, hp.n_max).cpu()
            )
        l, a = scaled_global_lattice_to_physical(
            out["scaled_lattice"], n, model.lattice_scaler,
            lattice_scale_method=model.lattice_scale_method,
        )
        lengths.append(l.cpu())
        angles.append(a.cpu())
        counts.extend(
            model.composition_counts(out["composition_logits"], n).cpu().numpy()
        )
        logits.append(out["composition_logits"].float().cpu())
        probs = F.softmax(out["composition_logits"].float(), dim=-1).cpu()
        for p, n_i in zip(probs, n.cpu()):
            legacy_counts.append(_largest_remainder_counts(p, int(n_i)).numpy())
    return {
        "composition_logits": torch.cat(logits),
        "n": torch.cat(n_used).numpy(),
        "n_expectation": torch.cat(n_exp).numpy(),
        "n_hard": torch.cat(n_hard).numpy(),
        "lengths": torch.cat(lengths).numpy(),
        "angles": torch.cat(angles).numpy(),
        "counts": counts,
        "legacy_counts": legacy_counts,
    }


def element_table(train_counts: np.ndarray, sample_counts: np.ndarray, top: int):
    train_frac = train_counts.sum(axis=0) / train_counts.sum()
    sample_frac = sample_counts.sum(axis=0) / sample_counts.sum()
    order = np.argsort(-np.maximum(train_frac, sample_frac))[:top]
    return [
        {
            "element": SYMBOLS[z],
            "train_atom_fraction": float(train_frac[z]),
            "sample_atom_fraction": float(sample_frac[z]),
        }
        for z in order
    ]


def build_report(train, val, samples, n_min, n_max, top_elements):
    train_vpa = cell_volume(train["lengths"], train["angles"]) / train["n"]
    sample_vpa = cell_volume(samples["lengths"], samples["angles"]) / samples["n"]
    train_comp = composition_stats(train["counts"])
    sample_comp = composition_stats(samples["counts"])
    legacy_comp = composition_stats(samples["legacy_counts"])
    vpa_lo, vpa_hi = np.quantile(train_vpa, [0.01, 0.99])
    ang_lo, ang_hi = train["angles"].min(), train["angles"].max()

    train_formulas = {reduced_formula(c) for c in train_comp["counts"]}
    sample_formulas = [reduced_formula(c) for c in sample_comp["counts"]]
    top_sampled = Counter(sample_formulas).most_common(5)

    def corr_logn_logv(d, vpa):
        return float(np.corrcoef(np.log(d["n"]), np.log(vpa * d["n"]))[0, 1])

    return {
        "num_train": int(len(train["n"])),
        "num_samples": int(len(samples["n"])),
        "atom_count": {
            "train": summary(train["n"]),
            "sampled": summary(samples["n"]),
            "sampled_expectation": summary(samples["n_expectation"]),
            "sampled_hard_bits": summary(samples["n_hard"]),
            "w1_sampled_vs_train": wasserstein_1d(samples["n"], train["n"]),
            "w1_expectation_vs_train": wasserstein_1d(samples["n_expectation"], train["n"]),
            "w1_hard_bits_vs_train": wasserstein_1d(samples["n_hard"], train["n"]),
            "tv_sampled_vs_train": histogram_tv(samples["n"], train["n"], n_min, n_max),
            "tv_expectation_vs_train": histogram_tv(samples["n_expectation"], train["n"], n_min, n_max),
            "tv_hard_bits_vs_train": histogram_tv(samples["n_hard"], train["n"], n_min, n_max),
            "frac_train_at_n_max": float((train["n"] >= n_max).mean()),
            "frac_sampled_at_n_max": float((samples["n"] >= n_max).mean()),
            "frac_expectation_at_n_max": float((samples["n_expectation"] >= n_max).mean()),
            "frac_hard_bits_at_n_max": float((samples["n_hard"] >= n_max).mean()),
            "frac_sampled_at_n_min": float((samples["n"] <= n_min).mean()),
            "val_posterior_accuracy": float((val["n_posterior"] == val["n"]).mean()),
            "val_posterior_within_2": float(
                (np.abs(val["n_posterior"] - val["n"]) <= 2).mean()
            ),
        },
        "volume_per_atom": {
            "train": summary(train_vpa),
            "sampled": summary(sample_vpa),
            "w1_sampled_vs_train": wasserstein_1d(sample_vpa, train_vpa),
            "frac_sampled_outside_train_1_99pct": float(
                ((sample_vpa < vpa_lo) | (sample_vpa > vpa_hi)).mean()
            ),
            "corr_logN_logV_train": corr_logn_logv(train, train_vpa),
            "corr_logN_logV_sampled": corr_logn_logv(samples, sample_vpa),
        },
        "angles": {
            "train": summary(train["angles"].ravel()),
            "sampled": summary(samples["angles"].ravel()),
            "frac_sampled_outside_train_range": float(
                ((samples["angles"] < ang_lo) | (samples["angles"] > ang_hi))
                .any(axis=1)
                .mean()
            ),
        },
        "composition": {
            "n_elements_train": summary(train_comp["n_elements"]),
            "n_elements_sampled": summary(sample_comp["n_elements"]),
            "n_elements_sampled_no_quota": summary(legacy_comp["n_elements"]),
            "frac_with_metal_sampled_no_quota": float(legacy_comp["has_metal"].mean()),
            "h_fraction_train": summary(train_comp["h_fraction"]),
            "h_fraction_sampled": summary(sample_comp["h_fraction"]),
            "metal_fraction_train": summary(train_comp["metal_fraction"]),
            "metal_fraction_sampled": summary(sample_comp["metal_fraction"]),
            "frac_with_metal_train": float(train_comp["has_metal"].mean()),
            "n_metal_elements_train_mean": float(
                (train_comp["counts"][:, METALS] > 0).sum(axis=1).mean()
            ),
            "frac_with_metal_sampled": float(sample_comp["has_metal"].mean()),
            "frac_with_carbon_train": float(train_comp["has_carbon"].mean()),
            "frac_with_carbon_sampled": float(sample_comp["has_carbon"].mean()),
            "frac_sampled_formula_in_train": float(
                np.mean([f in train_formulas for f in sample_formulas])
            ),
            "frac_unique_sampled_formulas": float(
                len(set(sample_formulas)) / max(len(sample_formulas), 1)
            ),
            "top_sampled_formulas": [
                {
                    "formula": "".join(f"{SYMBOLS[z]}{c}" for z, c in formula),
                    "fraction": count / len(sample_formulas),
                }
                for formula, count in top_sampled
            ],
            "elements": element_table(
                train_comp["counts"], sample_comp["counts"], top_elements
            ),
        },
    }


def reconstruction_scores(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Per-crystal composition decode (true N) scored against the real counts."""
    n = true.sum(axis=1)
    pred_metal, true_metal = pred[:, METALS], true[:, METALS]
    has_metal = true_metal.sum(axis=1) > 0
    same_metal = pred_metal.argmax(axis=1) == true_metal.argmax(axis=1)
    ratio = pred_metal.sum(axis=1)[has_metal] / true_metal.sum(axis=1)[has_metal]
    return {
        "metal_id_accuracy": float(same_metal[has_metal].mean()),
        "metal_count_ratio_median": float(np.median(ratio)),
        "metal_count_ratio_mean": float(ratio.mean()),
        "metal_count_exact": float(
            (pred_metal.sum(axis=1) == true_metal.sum(axis=1))[has_metal].mean()
        ),
        "wrong_atom_fraction": float((np.abs(pred - true).sum(axis=1) / (2 * n)).mean()),
        "n_elements_mean": float((pred > 0).sum(axis=1).mean()),
    }


def composition_sweep(model, samples, train, val, metal_modes, topks, quotas) -> list[dict]:
    """Prior-sample statistics and val reconstruction scores per decode setting."""
    train_counts = composition_stats(train["counts"])["counts"]
    train_frac = train_counts.sum(axis=0) / train_counts.sum()
    train_metal = train_counts[:, METALS].sum(axis=0)
    train_metal = train_metal / train_metal.sum()
    val_true = np.stack(val["counts"])
    n_prior = torch.as_tensor(samples["n"])
    n_val = torch.as_tensor(val["n"])
    settings = [
        (mode, k if mode != "none" else 0, q)
        for mode in metal_modes
        for k in (topks if mode != "none" else [0])
        for q in quotas
    ]
    rows = []
    for mode, k, quota in settings:
        decode = dict(metal_mode=mode, metal_topk=k, min_quota=quota)
        counts = model.composition_counts(
            samples["composition_logits"], n_prior, **decode
        ).numpy()
        comp = composition_stats(list(counts))
        frac = counts.sum(axis=0) / counts.sum()
        metal = counts[:, METALS].sum(axis=0)
        metal = metal / max(metal.sum(), 1)
        val_pred = model.composition_counts(
            val["composition_logits"], n_val, **decode
        ).numpy()
        rows.append({
            "metal_mode": mode,
            "metal_topk": k,
            "quota": quota,
            "n_elements": summary(comp["n_elements"]),
            "frac_with_metal": float(comp["has_metal"].mean()),
            "n_metal_elements_mean": float((counts[:, METALS] > 0).sum(axis=1).mean()),
            "metal_fraction_mean": float(comp["metal_fraction"].mean()),
            "element_fraction_l1_vs_train": float(np.abs(frac - train_frac).sum()),
            "metal_mix_l1_vs_train": float(np.abs(metal - train_metal).sum()),
            "val_reconstruction": reconstruction_scores(val_pred, val_true),
        })
    return rows


def print_report(report) -> None:
    def row(name, a, b):
        print(
            f"  {name:<22} train mean={a['mean']:8.3f} med={a['median']:8.3f} "
            f"[{a['q05']:.2f}, {a['q95']:.2f}] | sampled mean={b['mean']:8.3f} "
            f"med={b['median']:8.3f} [{b['q05']:.2f}, {b['q95']:.2f}]"
        )

    n = report["atom_count"]
    v = report["volume_per_atom"]
    a = report["angles"]
    c = report["composition"]
    print(f"\n=== Part A prior samples: {report['num_samples']} vs {report['num_train']} train ===")
    print("Atom count")
    row("N (model decode)", n["train"], n["sampled"])
    row("N (expectation)", n["train"], n["sampled_expectation"])
    row("N (hard bits)", n["train"], n["sampled_hard_bits"])
    for name, key in (("model decode", "sampled"), ("expectation", "expectation"),
                      ("hard bits", "hard_bits")):
        print(
            f"  {name:<13} W1={n[f'w1_{key}_vs_train']:.2f} "
            f"TV={n[f'tv_{key}_vs_train']:.3f} at n_max={n[f'frac_{key}_at_n_max']:.3f}"
        )
    print(
        f"  train at n_max={n['frac_train_at_n_max']:.3f} "
        f"sampled at n_min={n['frac_sampled_at_n_min']:.3f}"
    )
    print(
        f"  val posterior N accuracy={n['val_posterior_accuracy']:.3f} "
        f"within ±2={n['val_posterior_within_2']:.3f}"
    )
    print("Volume per atom (Å^3)")
    row("V/N", v["train"], v["sampled"])
    print(
        f"  W1={v['w1_sampled_vs_train']:.2f} outside train 1–99%="
        f"{v['frac_sampled_outside_train_1_99pct']:.3f} corr(logN, logV) "
        f"train={v['corr_logN_logV_train']:.3f} sampled={v['corr_logN_logV_sampled']:.3f}"
    )
    print("Angles (deg)")
    row("angles", a["train"], a["sampled"])
    print(f"  outside train range={a['frac_sampled_outside_train_range']:.3f}")
    print("Composition")
    row("# elements", c["n_elements_train"], c["n_elements_sampled"])
    row("# elements (no quota)", c["n_elements_train"], c["n_elements_sampled_no_quota"])
    row("H fraction", c["h_fraction_train"], c["h_fraction_sampled"])
    row("metal fraction", c["metal_fraction_train"], c["metal_fraction_sampled"])
    print(
        f"  has metal train={c['frac_with_metal_train']:.3f} sampled={c['frac_with_metal_sampled']:.3f} "
        f"(no quota {c['frac_with_metal_sampled_no_quota']:.3f}) | "
        f"has C train={c['frac_with_carbon_train']:.3f} sampled={c['frac_with_carbon_sampled']:.3f}"
    )
    print(
        f"  sampled formula seen in train={c['frac_sampled_formula_in_train']:.3f} "
        f"unique sampled formulas={c['frac_unique_sampled_formulas']:.3f}"
    )
    print("  top sampled formulas: " + ", ".join(
        f"{f['formula']} ({f['fraction']:.3f})" for f in c["top_sampled_formulas"]
    ))
    print("  element atom fractions (train → sampled):")
    for e in c["elements"]:
        print(
            f"    {e['element']:<3} {e['train_atom_fraction']:.4f} → "
            f"{e['sample_atom_fraction']:.4f}"
        )
    train_metals = report["composition"]["n_metal_elements_train_mean"]
    print(
        f"Composition sweep (train: # elements mean {c['n_elements_train']['mean']:.2f}, "
        f"metal elements mean {train_metals:.2f}, metal fraction mean "
        f"{c['metal_fraction_train']['mean']:.3f})"
    )
    print("  prior samples:")
    for r in report["composition_sweep"]:
        e = r["n_elements"]
        print(
            f"  metal={r['metal_mode']:<6} topk={r['metal_topk']} quota={r['quota']:<4} | "
            f"# elements mean={e['mean']:.2f} q95={e['q95']:.0f} | metal elements="
            f"{r['n_metal_elements_mean']:.2f} has metal={r['frac_with_metal']:.3f} "
            f"metal frac={r['metal_fraction_mean']:.3f} | L1 elements="
            f"{r['element_fraction_l1_vs_train']:.3f} metal mix={r['metal_mix_l1_vs_train']:.3f}"
        )
    print("  val reconstructions (z = mu of the real crystal, true N) vs real counts:")
    for r in report["composition_sweep"]:
        v = r["val_reconstruction"]
        print(
            f"  metal={r['metal_mode']:<6} topk={r['metal_topk']} quota={r['quota']:<4} | "
            f"right metal={v['metal_id_accuracy']:.3f} | metal atoms pred/true median="
            f"{v['metal_count_ratio_median']:.2f} mean={v['metal_count_ratio_mean']:.2f} "
            f"exact={v['metal_count_exact']:.3f} | wrong atoms={v['wrong_atom_fraction']:.3f} "
            f"| # elements={v['n_elements_mean']:.2f}"
        )


def plot(train, samples, out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot")
        return
    train_vpa = cell_volume(train["lengths"], train["angles"]) / train["n"]
    sample_vpa = cell_volume(samples["lengths"], samples["angles"]) / samples["n"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.arange(int(min(train["n"].min(), samples["n"].min())),
                     int(max(train["n"].max(), samples["n"].max())) + 2) - 0.5
    axes[0].hist(train["n"], bins=bins, density=True, alpha=0.5, label="train")
    axes[0].hist(samples["n"], bins=bins, density=True, alpha=0.5, label="sampled")
    axes[0].set_xlabel("atoms per cell")
    axes[0].legend()
    vbins = np.linspace(0, np.quantile(np.concatenate([train_vpa, sample_vpa]), 0.995), 80)
    axes[1].hist(train_vpa, bins=vbins, density=True, alpha=0.5, label="train")
    axes[1].hist(sample_vpa, bins=vbins, density=True, alpha=0.5, label="sampled")
    axes[1].set_xlabel("volume per atom (Å³)")
    axes[1].legend()
    axes[2].scatter(train["n"], train_vpa * train["n"], s=4, alpha=0.4, label="train")
    sub = slice(0, min(len(samples["n"]), 3000))
    axes[2].scatter(samples["n"][sub], (sample_vpa * samples["n"])[sub], s=4, alpha=0.4, label="sampled")
    axes[2].set_xlabel("atoms per cell")
    axes[2].set_ylabel("cell volume (Å³)")
    axes[2].set_yscale("log")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--chunk", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--top-elements", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--quotas", type=lambda s: [float(x) for x in s.split(",")],
        default=[1.0, 1.5],
        help="composition_min_quota values to compare",
    )
    parser.add_argument(
        "--metal-modes", type=lambda s: s.split(","),
        default=["none", "top1", "sample"],
        help="composition_metal_mode values to compare",
    )
    parser.add_argument(
        "--topks", type=lambda s: [int(x) for x in s.split(",")],
        default=[0, 1, 3],
        help="composition_metal_topk values to compare (0 = all metals)",
    )
    parser.add_argument("--standard-normal", action="store_true",
                        help="sample z ~ N(0, I) instead of latent_stats.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    run_dir = Path(args.run_dir).resolve()
    model, cfg, checkpoint = load_prior_run(run_dir, device)
    print(f"Part A checkpoint: {checkpoint}")

    latent_stats = None
    if not args.standard_normal:
        stats_path = run_dir / "latent_stats.pt"
        if not stats_path.is_file():
            raise FileNotFoundError(
                f"{stats_path} missing; run fit_latent_stats.py or pass --standard-normal"
            )
        latent_stats = torch.load(stats_path, map_location=device, weights_only=False)

    cfg.data.datamodule.batch_size.train = args.batch_size
    cfg.data.datamodule.batch_size.val = args.batch_size
    datamodule = hydra.utils.instantiate(
        cfg.data.datamodule, scaler_path=str(run_dir), _recursive_=False
    )
    datamodule.setup("fit")
    train = reference_split(model, datamodule.train_dataloader(shuffle=False), device)
    val_loader = datamodule.val_dataloader()
    if isinstance(val_loader, (list, tuple)):
        val_loader = val_loader[0]
    val = reference_split(model, val_loader, device)
    samples = sample_prior(model, latent_stats, args.num_samples, args.chunk)

    hp = model.hparams
    report = build_report(train, val, samples, int(hp.n_min), int(hp.n_max), args.top_elements)
    report["composition_sweep"] = composition_sweep(
        model, samples, train, val, args.metal_modes, args.topks, args.quotas
    )
    report["checkpoint"] = str(checkpoint)
    report["latent"] = "standard_normal" if args.standard_normal else "latent_stats"
    print_report(report)

    suffix = "_stdnormal" if args.standard_normal else ""
    out_json = run_dir / f"prior_sample_check{suffix}.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_json}")
    plot(train, samples, run_dir / f"prior_sample_check{suffix}.png")


if __name__ == "__main__":
    main()
