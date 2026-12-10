"""CPU unit/smoke test for Crystal-Graph descriptors, diverse selection, and ascent."""

from __future__ import annotations

import numpy as np
import torch

from after_break.crystal_graph_utils import (
    STRUCT_DESC_DIM,
    UMA_ROLE_DESC_DIM,
    GraphWhitener,
    UMACrystalGraphTargeter,
    _project_noncompressing_displacements,
    cellpar_to_matrix,
    cell_volume,
    matrix_to_cellpar,
    periodic_pair_distances,
    select_diverse_crystal_graphs,
    structural_graph_descriptor,
    uma_role_graph_descriptor,
)
from after_break.graph_energy_ascent import (
    GraphEnergyCompatibilityScorer,
    LatentEnergyAscentPotential,
)


def main() -> None:
    rng = np.random.default_rng(7)
    torch.manual_seed(7)

    # 1) Triclinic cellpar <-> matrix round-trip
    lengths = np.array([12.4, 15.1, 18.7], dtype=np.float64)
    angles = np.array([82.5, 97.0, 108.3], dtype=np.float64)
    cell = cellpar_to_matrix(lengths, angles)
    l_rec, a_rec = matrix_to_cellpar(cell)
    assert np.allclose(lengths, l_rec, atol=1e-6), (lengths, l_rec)
    assert np.allclose(angles, a_rec, atol=1e-5), (angles, a_rec)

    # 2) Periodic distance symmetry & non-compression projection
    frac = rng.uniform(0.0, 1.0, size=(24, 3))
    dist, vec = periodic_pair_distances(frac, cell, return_vectors=True)
    assert dist.shape == (24, 24) and vec.shape == (24, 24, 3)
    assert np.allclose(dist, dist.T, atol=1e-6, equal_nan=True)

    # Create a synthetic short bond (1.10 A) and verify compressing step is projected out
    frac_bond = np.zeros((2, 3), dtype=np.float64)
    frac_bond[0] = [0.5, 0.5, 0.5]
    frac_bond[1] = [0.5 + 1.10 / 12.4, 0.5, 0.5]
    step_compress = np.array([[0.05, 0.0, 0.0], [-0.05, 0.0, 0.0]], dtype=np.float64)
    proj = _project_noncompressing_displacements(
        step_compress, frac_bond, cell, close_cutoff_A=1.30
    )
    d_before = periodic_pair_distances(frac_bond, cell)[0, 1]
    pos_after = frac_bond @ cell + proj
    frac_after = np.mod(pos_after @ np.linalg.inv(cell), 1.0)
    d_after = periodic_pair_distances(frac_after, cell)[0, 1]
    assert d_after >= d_before - 1e-6, f"bond compressed: {d_before} -> {d_after}"

    # 3) Crystal-graph descriptors distinguish crystals with IDENTICAL element sets {C,H,O,Zn}
    s_list, u_list = [], []
    energies = []
    for i in range(16):
        # All 16 crystals have the EXACT same element set {1, 6, 8, 30}, so old BB Jaccard == 1.0!
        n_zn = 2 if i % 2 == 0 else 4
        n_o = 6 if i % 3 == 0 else 10
        n_c = 16
        n_h = 36 - n_zn - n_o - n_c
        z = np.array([30] * n_zn + [8] * n_o + [6] * n_c + [1] * n_h, dtype=np.int64)
        f = rng.uniform(0.0, 1.0, size=(len(z), 3))
        ln = lengths * (1.0 + 0.03 * (i % 4))
        s = structural_graph_descriptor(z, f, ln, angles)
        nodes = torch.randn(len(z), 384) + 0.4 * i
        u = uma_role_graph_descriptor(nodes, z)
        assert s.shape == (STRUCT_DESC_DIM,)
        assert u.shape == (UMA_ROLE_DESC_DIM,)
        s_list.append(s)
        u_list.append(u)
        energies.append(-700.0 + 0.2 * i)

    s_t = torch.from_numpy(np.stack(s_list))
    u_t = torch.from_numpy(np.stack(u_list))
    w = GraphWhitener.fit(s_t, u_t)
    psi = w.transform(s_t, u_t)
    assert psi.shape == (16, UMA_ROLE_DESC_DIM + STRUCT_DESC_DIM)

    picks = select_diverse_crystal_graphs(
        list(range(16)),
        psi,
        torch.tensor(energies),
        e_query=-699.5,
        k=5,
    )
    assert len(picks) == 5
    non_anchor_cos = np.mean([p["graph_cos_to_anchor"] for p in picks[1:]])
    assert non_anchor_cos < 0.90, f"expected diverse graphs, got cos={non_anchor_cos}"

    # 4) Contrastive scorer + K-step differentiable latent energy ascent
    gdim = psi.shape[1]
    scorer = GraphEnergyCompatibilityScorer(graph_dim=gdim, hidden_dim=64)
    sc = scorer(psi[:5].unsqueeze(0), torch.tensor([-699.5]), torch.tensor([36]))
    assert sc.shape == (1, 5)

    ascent = LatentEnergyAscentPotential(
        latent_dim=32, graph_dim=gdim, hidden_dim=64, ascent_steps=4
    )
    z0 = torch.randn(4, 32)
    z_target = z0 + 0.2
    z_out = ascent.ascend(
        z0,
        psi[:4],
        torch.tensor([-700.0, -701.0, -702.0, -703.0]),
        torch.tensor([-699.0, -700.5, -703.0, -701.0]),
        torch.tensor([36, 36, 36, 36]),
        create_graph=True,
    )
    loss = (z_out - z_target).pow(2).mean()
    loss.backward()
    assert ascent.raw_step_sizes.grad is not None

    # 5) Test UMACrystalGraphTargeter solver on a mock harmonic crystal potential
    #    (both energy descent E_0 > e_query AND energy ascent from stationary min E_0 < e_query)
    class _MockHarmonicTargeter(UMACrystalGraphTargeter):
        def __init__(self, f_eq: np.ndarray, v_eq: float, e_min: float = -700.0):
            self.f_eq = f_eq.copy()
            self.v_eq = float(v_eq)
            self.e_min = float(e_min)
            self._stress_sign = None

        def evaluate(self, frac, types, cell, *, need_grads=True):
            vol = cell_volume(cell)
            pos = np.mod(frac, 1.0) @ cell
            pos_eq = self.f_eq @ cell
            dr = pos - pos_eq
            k_atom = 4.0
            k_vol = 0.08
            energy = (
                self.e_min
                + 0.5 * k_atom * float(np.sum(dr * dr))
                + 0.5 * k_vol * (vol - self.v_eq) ** 2
            )
            if not need_grads:
                return energy, None, None
            forces = -k_atom * dr
            # dE/d_strain = V * dE/dV * I = V * k_vol * (V - V_eq) * I => stress = k_vol * (V - V_eq) * I
            stress = k_vol * (vol - self.v_eq) * np.eye(3)
            return energy, forces, stress

        def encode_l012_nodes(self, frac, types, lengths, angles):
            return torch.zeros((len(types), 384), dtype=torch.float32)

    # Well-separated cubic 8-atom lattice (d_min ~ 5 A)
    f_eq = np.array(
        [[i, j, k] for i in (0.25, 0.75) for j in (0.25, 0.75) for k in (0.25, 0.75)],
        dtype=np.float64,
    )
    z8 = np.array([30, 8, 8, 6, 6, 6, 1, 1], dtype=np.int64)
    len_eq = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    ang_eq = np.array([90.0, 90.0, 90.0], dtype=np.float64)
    mock = _MockHarmonicTargeter(f_eq, v_eq=1000.0, e_min=-700.0)

    # 5a) Energy DESCENT: start strained at E_0 > e_query (-695 eV) -> target -698.5 eV
    res_desc = mock.target_crystal_graph(
        f_eq + 0.03, z8, len_eq * 1.03, ang_eq, e_query=-698.5, steps=12
    )
    assert res_desc["abs_err_end"] < res_desc["abs_err_start"] * 0.25, res_desc

    # 5b) Energy ASCENT from exact stationary minimum (F=0, sigma=0, E=-700) -> target -697.0 eV
    res_asc = mock.target_crystal_graph(
        f_eq, z8, len_eq, ang_eq, e_query=-697.0, steps=12
    )
    assert res_asc["abs_err_end"] < res_asc["abs_err_start"] * 0.35, res_asc
    assert res_asc["dmin_end"] > 4.0, res_asc

    print(
        f"SMOKE OK: psi={tuple(psi.shape)} non_anchor_cos={non_anchor_cos:.3f} "
        f"bond_guard={d_before:.3f}->{d_after:.3f}A "
        f"descent_err={res_desc['abs_err_start']:.2f}->{res_desc['abs_err_end']:.3f}eV "
        f"ascent_err={res_asc['abs_err_start']:.2f}->{res_asc['abs_err_end']:.3f}eV"
    )


if __name__ == "__main__":
    main()
