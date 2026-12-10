"""Analytic checks of the SDF pore descriptors + a timing run on real MOFs."""
import io, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pore_sdf import free_radius_grid, pore_descriptors, percolating_axes, pore_limiting_radius, FEATURES

# one C atom (vdW 1.7) at the centre of a 10 A cubic cell: R at the cell corner = 5*sqrt(3) - 1.7
cell = np.eye(3) * 10.0
r, h, vol = free_radius_grid([6], [[0.5, 0.5, 0.5]], cell, spacing=0.5)
exp = 5 * np.sqrt(3) - 1.7
print("max R", r.max(), "expected ~", exp)
assert abs(r.max() - exp) < 0.5   # grid is cell-centred (corner point is 0.43 A inside)
assert r.min() < -1.0         # grid points near the atom core are inside the framework
# a sphere lattice (single atom per 10 A cell) is a fully connected 3D pore network
assert percolating_axes(r >= 1.0) == 3
pl = pore_limiting_radius(r)
print("PLD radius", pl)
assert 4.75 <= pl <= 5.4   # edge channel: 5*sqrt(2) - 1.7 = 5.37
# a slab of atoms filling the xy plane (z=0.5): channels only inside the slab plane? no -> blocks z
numbers = [6] * 25
frac = np.array([[i / 5 + 0.1, j / 5 + 0.1, 0.5] for i in range(5) for j in range(5)])
cell2 = np.diag([10.0, 10.0, 10.0])
r2, h2, _ = free_radius_grid(numbers, frac, cell2, spacing=0.5)
print("slab perc axes at p=1.0:", percolating_axes(r2 >= 1.0))
assert percolating_axes(r2 >= 1.0) == 2   # x and y open between the slab layers, z blocked
# descriptors vector
d = pore_descriptors([6], [[0.5, 0.5, 0.5]], cell)
assert len(d) == len(FEATURES) and np.isfinite(d).all()
print(dict(zip(FEATURES, d.round(3))))
# real MOFs
import pandas as pd
from ase.io import read
df = pd.read_csv("baselines/crystalflow/data/odac_nle150/test.csv", usecols=["mof_name", "cif"]).drop_duplicates("mof_name").head(8)
t = time.time()
for name, cif in zip(df.mof_name, df.cif):
    a = read(io.StringIO(cif), format="cif")
    f = dict(zip(FEATURES, pore_descriptors(a.get_atomic_numbers(), a.get_scaled_positions(), a.cell.array)))
    print(f"{name[:14]:14s} N={len(a):3d} LCD={f['lcd']:.2f} PLD={f['pld']:.2f} void={f['void_fraction']:.2f} "
          f"acc1.65={f['acc_1.65']:.3f} perc1.65={f['perc_1.65']:.0f} rho={f['density']:.2f}")
print("sec/crystal", (time.time() - t) / len(df))
print("SMOKE OK")
