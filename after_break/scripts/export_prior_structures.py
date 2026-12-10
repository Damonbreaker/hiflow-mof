"""Write Part A starting structures (Part B t=0) as CIFs for inspection.

Part A predicts N, lattice and composition; coordinates are placed exactly as
Part B does (random, >= d_min Å apart). Two sets:

  prior/   z ~ latent_stats.pt, predicted N (what generation starts from)
  recon/   real val crystals encoded by Part A, true N (what Part B training
           starts from), each next to the real structure (*_true.cif)

    python after_break/scripts/export_prior_structures.py \
        --run-dir <PART_A_RUN_DIR> --num-prior 20 --num-recon 10

``--num-recon 0`` skips the dataset (no UMA embeddings needed; fast on CPU).
Writes ``summary.csv`` and, with ``--png``, a contact sheet per set.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import hydra
import numpy as np
import torch
from ase import Atoms

from after_break.checkpoints import load_prior_run
from after_break.coord_init import min_distance_frac_coords
from aligned_pipeline.io import write_cif
from diffcsp.common.data_utils import lattice_params_to_matrix_torch


def min_pair_distance(atoms: Atoms) -> float:
    if len(atoms) < 2:
        return float("nan")
    d = atoms.get_all_distances(mic=True)
    return float(d[np.triu_indices(len(atoms), k=1)].min())


def write_set(out_dir: Path, name: str, atom_types, frac_coords, lattice):
    atom_types = atom_types.cpu().numpy()
    frac_coords = frac_coords.cpu().numpy()
    lattice = lattice.cpu().numpy()
    write_cif(out_dir / f"{name}.cif", atom_types, frac_coords, lattice)
    atoms = Atoms(numbers=atom_types, scaled_positions=frac_coords % 1.0, cell=lattice, pbc=True)
    a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
    return atoms, {
        "name": name,
        "num_atoms": len(atoms),
        "formula": atoms.get_chemical_formula(mode="hill"),
        "a": round(a, 3), "b": round(b, 3), "c": round(c, 3),
        "alpha": round(alpha, 2), "beta": round(beta, 2), "gamma": round(gamma, 2),
        "volume": round(atoms.get_volume(), 1),
        "volume_per_atom": round(atoms.get_volume() / len(atoms), 2),
        "min_distance": round(min_pair_distance(atoms), 3),
    }


def split_crystals(num_atoms, *tensors):
    offset = 0
    for i, n_t in enumerate(num_atoms):
        n = int(n_t)
        yield i, [t[offset : offset + n] for t in tensors]
        offset += n


@torch.no_grad()
def export_prior(model, latent_stats, num, d_min, out_dir):
    z = model.sample_latent(num, latent_stats)
    src = model.predict_sources(z)
    lat = src["lattice"].lattice_mat
    coords = min_distance_frac_coords(lat, src["num_atoms"], d_min=d_min)
    rows, structures = [], []
    for i, (types, frac) in split_crystals(src["num_atoms"], src["atom_types"], coords):
        atoms, row = write_set(out_dir, f"prior_{i:03d}", types, frac, lat[i])
        rows.append(row)
        structures.append((row["name"], atoms))
    return rows, structures


@torch.no_grad()
def export_recon(model, cfg, run_dir, num, d_min, out_dir, device):
    """Random val crystals (consecutive rows are often one MOF's adsorbate configs)."""
    datamodule = hydra.utils.instantiate(
        cfg.data.datamodule, scaler_path=str(run_dir), _recursive_=False
    )
    datamodule.setup("fit")
    loader = datamodule.val_dataloader()
    if isinstance(loader, (list, tuple)):
        loader = loader[0]
    dataset = loader.dataset
    picks = torch.randperm(len(dataset))[:num].tolist()
    batch = loader.collate_fn([dataset[i] for i in picks]).to(device)
    _, mu, _ = model.encode(batch)
    src = model.predict_sources(mu, num_atoms=batch.num_atoms, posterior=True)
    lat = src["lattice"].lattice_mat
    coords = min_distance_frac_coords(lat, batch.num_atoms, d_min=d_min)
    true_lat = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
    rows, structures = [], []
    pairs = zip(
        split_crystals(batch.num_atoms, src["atom_types"], coords),
        split_crystals(batch.num_atoms, batch.atom_types, batch.frac_coords),
    )
    for (i, (types, frac)), (_, (t_types, t_frac)) in pairs:
        base = f"recon_{i:03d}"
        t_atoms, t_row = write_set(out_dir, f"{base}_true", t_types, t_frac, true_lat[i])
        p_atoms, p_row = write_set(out_dir, f"{base}_partA", types, frac, lat[i])
        t_row["val_index"] = p_row["val_index"] = picks[i]
        rows += [t_row, p_row]
        structures += [(t_row["name"], t_atoms), (p_row["name"], p_atoms)]
    return rows, structures


def contact_sheet(structures, path: Path, cols: int) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from ase.visualize.plot import plot_atoms
    except ImportError:
        print("matplotlib not available; skipping png")
        return
    rows = (len(structures) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, atoms) in zip(axes.ravel(), structures):
        plot_atoms(atoms, ax, radii=0.4, rotation="10x,20y,0z", show_unit_cell=2)
        ax.set_title(f"{name}\n{atoms.get_chemical_formula(mode='hill')}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"wrote {path}")


def write_summary(rows, path: Path) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", default=None, help="default <run-dir>/partA_structures")
    parser.add_argument("--num-prior", type=int, default=20)
    parser.add_argument("--num-recon", type=int, default=10)
    parser.add_argument("--d-min", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--png", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir or run_dir / "partA_structures").resolve()
    model, cfg, checkpoint = load_prior_run(run_dir, device)
    print(f"Part A checkpoint: {checkpoint}")

    if args.num_prior > 0:
        stats = torch.load(run_dir / "latent_stats.pt", map_location=device, weights_only=False)
        rows, structures = export_prior(
            model, stats, args.num_prior, args.d_min, out_dir / "prior"
        )
        write_summary(rows, out_dir / "prior" / "summary.csv")
        if args.png:
            contact_sheet(structures, out_dir / "prior" / "prior_sheet.png", cols=5)

    if args.num_recon > 0:
        rows, structures = export_recon(
            model, cfg, run_dir, args.num_recon, args.d_min, out_dir / "recon", device
        )
        write_summary(rows, out_dir / "recon" / "summary.csv")
        if args.png:
            contact_sheet(structures, out_dir / "recon" / "recon_sheet.png", cols=4)
    print(f"CIFs in {out_dir}")


if __name__ == "__main__":
    main()
