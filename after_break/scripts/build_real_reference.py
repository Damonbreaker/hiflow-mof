#!/usr/bin/env python3
"""Real test crystals in ``eval_gen.pt`` form: the data ceiling for every GenEval row.

Composition validity under SMACT is a property of the chemistry as much as of the
generator, and Open DAC frameworks contain metals and oxidation states SMACT does
not cover. Scoring a random sample of real test crystals with exactly the metrics
used for generated crystals tells the reader how much validity a perfect generator
could show. The sample is also the sampling-noise floor of the Wasserstein distances.

    python after_break/scripts/build_real_reference.py \
        --csv $ODAC_DATA_ROOT/test.csv --out-dir $PAPER_DIR/real_test --n 1000

Then run ``compute_gen_metrics.py --root-path <out-dir> --gt-file <csv>`` as usual.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _parse(cif: str):
    """frac_coords, atomic numbers, lengths, angles from a CIF string."""
    try:
        from pymatgen.core.structure import Structure

        s = Structure.from_str(cif, fmt="cif")
        return (
            np.asarray(s.frac_coords, dtype=np.float32),
            np.asarray([site.specie.Z for site in s], dtype=np.int64),
            np.asarray(s.lattice.abc, dtype=np.float32),
            np.asarray(s.lattice.angles, dtype=np.float32),
        )
    except ImportError:
        from ase.io import read

        a = read(io.StringIO(cif), format="cif")
        cell = a.cell.cellpar()
        return (
            a.get_scaled_positions().astype(np.float32),
            a.get_atomic_numbers().astype(np.int64),
            cell[:3].astype(np.float32),
            cell[3:].astype(np.float32),
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", required=True, help="Test CSV with a cif column")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    frame = pd.read_csv(args.csv, usecols=["material_id", "cif"])
    idx = np.random.default_rng(args.seed).permutation(len(frame))
    fracs, types, lens, angs, counts, ids = [], [], [], [], [], []
    for i in idx:
        if len(ids) >= args.n:
            break
        try:
            f, z, l, a = _parse(frame["cif"].iloc[i])
        except Exception:
            continue
        fracs.append(f)
        types.append(z)
        lens.append(l)
        angs.append(a)
        counts.append(len(z))
        ids.append(str(frame["material_id"].iloc[i]))
    if not ids:
        raise SystemExit("no crystal could be parsed")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "frac_coords": torch.from_numpy(np.concatenate(fracs)),
            "atom_types": torch.from_numpy(np.concatenate(types)),
            "lengths": torch.from_numpy(np.stack(lens)),
            "angles": torch.from_numpy(np.stack(angs)),
            "num_atoms": torch.tensor(counts, dtype=torch.long),
            "eval_setting": {"source": "real_test_crystals", "n": len(ids), "seed": args.seed},
        },
        out / "eval_gen.pt",
    )
    (out / "material_ids.json").write_text(json.dumps(ids))
    print(f"wrote {len(ids)} real test crystals to {out}")


if __name__ == "__main__":
    main()
