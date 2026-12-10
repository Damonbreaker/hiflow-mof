"""Crystal-graph descriptors + live UMA query-energy gradient targeting (Ablation 19).

Why this module exists
----------------------
1. Element-set MOFid fallback collapsed to Jaccard = 1.0 across energy pools,
   and whole-crystal mean-pooled UMA collapsed to cosine ~ 0.987 (JEPA).
   Representing each crystal as an MPNN crystal graph — role-resolved UMA node
   moments (metal / heteroatom / organic scaffold + per-channel std) +
   periodic radial-chemical edge histograms (M-X, X-X, M-M) + exact
   stoichiometry and cell geometry — cleanly separates candidate structures.
2. Given a neighbor crystal graph G_0 and a target query energy e_query, live
   UMA (``uma-s-1p2``, ``task="odac"``) provides exact analytical forces and
   virial stress on the periodic crystal graph. A barrier-protected damped
   Gauss-Newton / Polyak solver performs gradient ascent on
   ``-0.5 * (E_UMA(G) - e_query)^2`` to move G_0 onto the constant-energy
   manifold ``E_UMA(G_target) ≈ e_query`` without compressing covalent bonds,
   then re-extracts live ``[N, 384]`` ``l0_l1_l2`` UMA node features for
   Stage-2/3 atomistic flow.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

NONMETALS_SET = frozenset(
    {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54}
)
HETERO_NONMETALS_SET = frozenset({5, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 52, 53})
ORGANIC_SCAFFOLD_SET = frozenset({1, 6})

RDF_N_BINS = 14
RDF_R_MIN = 0.9
RDF_R_MAX = 6.0
STRUCT_DESC_DIM = 100 + 12 + 3 * RDF_N_BINS  # 154
UMA_ROLE_DESC_DIM = 4 * 384 + 4  # 1540

_SHIFTS_27 = np.array(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.float64,
)


def cellpar_to_matrix(lengths: Sequence[float], angles_deg: Sequence[float]) -> np.ndarray:
    """Crystallographic (a,b,c, alpha,beta,gamma) -> [3,3] row-vector cell matrix."""
    a, b, c = (float(lengths[0]), float(lengths[1]), float(lengths[2]))
    alpha, beta, gamma = (
        math.radians(float(angles_deg[0])),
        math.radians(float(angles_deg[1])),
        math.radians(float(angles_deg[2])),
    )
    cos_a, cos_b, cos_g = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sin_g = max(math.sin(gamma), 1e-8)
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = max(c * c - cx * cx - cy * cy, 1e-10)
    cz = math.sqrt(cz_sq)
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * cos_g, b * sin_g, 0.0],
            [cx, cy, cz],
        ],
        dtype=np.float64,
    )


def matrix_to_cellpar(cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[3,3] row-vector cell matrix -> (lengths[3], angles_deg[3])."""
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    lengths = np.linalg.norm(cell, axis=1).clip(min=1e-8)
    a_vec, b_vec, c_vec = cell[0], cell[1], cell[2]
    cos_alpha = float(np.dot(b_vec, c_vec) / (lengths[1] * lengths[2]))
    cos_beta = float(np.dot(a_vec, c_vec) / (lengths[0] * lengths[2]))
    cos_gamma = float(np.dot(a_vec, b_vec) / (lengths[0] * lengths[1]))
    angles = np.degrees(
        np.arccos(np.clip([cos_alpha, cos_beta, cos_gamma], -0.999999, 0.999999))
    )
    return lengths.astype(np.float64), angles.astype(np.float64)


def cell_volume(cell: np.ndarray) -> float:
    return float(abs(np.linalg.det(np.asarray(cell, dtype=np.float64).reshape(3, 3))))


def _perpendicular_heights(cell: np.ndarray) -> np.ndarray:
    vol = max(cell_volume(cell), 1e-8)
    areas = np.array(
        [
            np.linalg.norm(np.cross(cell[1], cell[2])),
            np.linalg.norm(np.cross(cell[2], cell[0])),
            np.linalg.norm(np.cross(cell[0], cell[1])),
        ],
        dtype=np.float64,
    ).clip(min=1e-8)
    return vol / areas


def periodic_pair_distances(
    frac: np.ndarray,
    cell: np.ndarray,
    *,
    return_vectors: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact minimum-image pairwise distance matrix [N, N] (diagonal = inf).

    When ``return_vectors=True``, also returns displacement vectors ``r_i - r_j``
    under the minimum image convention, shape ``[N, N, 3]``.
    """
    frac = np.mod(np.asarray(frac, dtype=np.float64), 1.0)
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    n = int(frac.shape[0])
    if n <= 1:
        d = np.full((n, n), np.inf, dtype=np.float64)
        if return_vectors:
            return d, np.zeros((n, n, 3), dtype=np.float64)
        return d

    # df[i, j] = wrapped(f_i - f_j) in [-0.5, 0.5)
    df = frac[:, None, :] - frac[None, :, :]
    df -= np.round(df)
    heights = _perpendicular_heights(cell)
    lengths = np.linalg.norm(cell, axis=1)
    cos_ab = abs(float(np.dot(cell[0], cell[1])) / max(lengths[0] * lengths[1], 1e-8))
    cos_ac = abs(float(np.dot(cell[0], cell[2])) / max(lengths[0] * lengths[2], 1e-8))
    cos_bc = abs(float(np.dot(cell[1], cell[2])) / max(lengths[1] * lengths[2], 1e-8))
    orth_like = (
        float(heights.min()) >= 2.0 * RDF_R_MAX
        and max(cos_ab, cos_ac, cos_bc) < 0.35
        and not return_vectors
    )
    if orth_like:
        vec = df @ cell
        dist = np.linalg.norm(vec, axis=-1)
        np.fill_diagonal(dist, np.inf)
        return dist

    base = df @ cell  # [N, N, 3]
    shift_cart = _SHIFTS_27 @ cell  # [27, 3]
    cand = base[:, :, None, :] + shift_cart[None, None, :, :]  # [N, N, 27, 3]
    dist2 = np.einsum("ijkm,ijkm->ijk", cand, cand)
    # Self-image (i == j, shift == [0,0,0] at index 13) must be excluded so
    # diagonal holds the shortest periodic self-image if needed, then inf.
    best_k = np.argmin(dist2, axis=2)
    dist = np.sqrt(np.take_along_axis(dist2, best_k[:, :, None], axis=2)[:, :, 0])
    np.fill_diagonal(dist, np.inf)
    if not return_vectors:
        return dist
    idx = best_k[:, :, None, None]
    best_vec = np.take_along_axis(cand, np.repeat(idx, 3, axis=3), axis=2)[:, :, 0, :]
    return dist, best_vec


def min_interatomic_distance(
    frac: np.ndarray, lengths: Sequence[float], angles: Sequence[float]
) -> float:
    cell = cellpar_to_matrix(lengths, angles)
    dist = periodic_pair_distances(frac, cell, return_vectors=False)
    if dist.size == 0:
        return float("inf")
    return float(np.min(dist))


def structural_graph_descriptor(
    atom_types: Sequence[int] | np.ndarray,
    frac: np.ndarray,
    lengths: Sequence[float],
    angles: Sequence[float],
) -> np.ndarray:
    """[154]-d MPNN-input structural & chemical crystal-graph descriptor.

    Blocks:
      - stoichiometry fractions [100]
      - cell + composition summary scalars [12]
      - 3-channel Gaussian radial distribution (M-X, X-X, M-M) [42]
    """
    z = np.asarray(atom_types, dtype=np.int64).reshape(-1)
    n = max(int(z.shape[0]), 1)
    frac = np.mod(np.asarray(frac, dtype=np.float64).reshape(n, 3), 1.0)
    lengths_arr = np.asarray(lengths, dtype=np.float64).reshape(3)
    angles_arr = np.asarray(angles, dtype=np.float64).reshape(3)
    cell = cellpar_to_matrix(lengths_arr, angles_arr)
    vol = max(cell_volume(cell), 1.0)

    # 1) Exact stoichiometry fractions [100]
    stoich = np.zeros(100, dtype=np.float32)
    zc = np.clip(z - 1, 0, 99)
    np.add.at(stoich, zc, 1.0 / float(n))

    is_metal = np.array([int(el) not in NONMETALS_SET for el in z.tolist()], dtype=bool)
    is_hetero = np.array(
        [int(el) in HETERO_NONMETALS_SET for el in z.tolist()], dtype=bool
    )
    metal_frac = float(is_metal.mean())
    hetero_frac = float(is_hetero.mean())
    n_elems = float(len(set(z.tolist()))) / 10.0

    # 2) Permutation-invariant cell + count scalars [12]
    sorted_len = np.sort(lengths_arr) / 30.0
    sorted_cos = np.sort(np.cos(np.radians(angles_arr)))
    vol_per_atom = (vol / float(n)) / 30.0
    density = (float(n) / vol) * 10.0
    scalars = np.array(
        [
            float(n) / 150.0,
            math.log(max(n, 1)) / math.log(150.0),
            vol_per_atom,
            density,
            sorted_len[0],
            sorted_len[1],
            sorted_len[2],
            sorted_cos[0],
            sorted_cos[1],
            sorted_cos[2],
            metal_frac,
            hetero_frac + 0.1 * n_elems,
        ],
        dtype=np.float32,
    )

    # 3) 3-channel periodic radial basis histogram [42]
    centers = np.linspace(RDF_R_MIN, RDF_R_MAX, RDF_N_BINS, dtype=np.float64)
    width = (RDF_R_MAX - RDF_R_MIN) / float(RDF_N_BINS - 1)
    gamma = 1.0 / max(width * width, 1e-6)

    dist = periodic_pair_distances(frac, cell, return_vectors=False)
    iu, ju = np.triu_indices(n, k=1)
    d_pair = dist[iu, ju]
    keep = np.isfinite(d_pair) & (d_pair <= RDF_R_MAX + 2.0 * width)
    rdf = np.zeros((3, RDF_N_BINS), dtype=np.float64)
    if np.any(keep):
        d_k = d_pair[keep]
        mi = is_metal[iu[keep]]
        mj = is_metal[ju[keep]]
        rbf = np.exp(-gamma * (d_k[:, None] - centers[None, :]) ** 2)
        mask_mx = mi ^ mj
        mask_xx = (~mi) & (~mj)
        mask_mm = mi & mj
        if np.any(mask_mx):
            rdf[0] = rbf[mask_mx].sum(axis=0) / float(n)
        if np.any(mask_xx):
            rdf[1] = rbf[mask_xx].sum(axis=0) / float(n)
        if np.any(mask_mm):
            rdf[2] = rbf[mask_mm].sum(axis=0) / float(n)

    out = np.concatenate([stoich, scalars, rdf.reshape(-1).astype(np.float32)], axis=0)
    assert out.shape == (STRUCT_DESC_DIM,), out.shape
    return out


def uma_role_graph_descriptor(
    uma_nodes: torch.Tensor | np.ndarray,
    atom_types: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """[1540]-d role-resolved MPNN graph descriptor from [N, 384] UMA nodes.

    Separates metal SBU nodes, coordination heteroatoms (O/N/S/halogens), and
    organic C/H scaffold, plus per-channel standard deviation across sites.
    """
    h = (
        uma_nodes.detach().cpu().float().numpy()
        if torch.is_tensor(uma_nodes)
        else np.asarray(uma_nodes, dtype=np.float32)
    )
    z = np.asarray(atom_types, dtype=np.int64).reshape(-1)
    n = int(z.shape[0])
    if h.shape != (n, 384):
        raise ValueError(f"expected uma_nodes ({n}, 384), got {h.shape}")

    is_metal = np.array([int(el) not in NONMETALS_SET for el in z.tolist()], dtype=bool)
    is_hetero = np.array(
        [int(el) in HETERO_NONMETALS_SET for el in z.tolist()], dtype=bool
    )
    is_org = ~(is_metal | is_hetero)

    def _safe_mean(mask: np.ndarray) -> np.ndarray:
        if np.any(mask):
            return h[mask].mean(axis=0).astype(np.float32)
        return np.zeros(384, dtype=np.float32)

    h_metal = _safe_mean(is_metal)
    h_hetero = _safe_mean(is_hetero)
    h_org = _safe_mean(is_org)
    h_std = h.std(axis=0).astype(np.float32) if n > 1 else np.zeros(384, dtype=np.float32)
    role_meta = np.array(
        [
            1.0 if np.any(is_metal) else 0.0,
            float(is_metal.mean()),
            float(is_hetero.mean()),
            float(is_org.mean()),
        ],
        dtype=np.float32,
    )
    out = np.concatenate([h_metal, h_hetero, h_org, h_std, role_meta], axis=0)
    assert out.shape == (UMA_ROLE_DESC_DIM,), out.shape
    return out


@dataclass
class GraphWhitener:
    """Block-balanced standardization so UMA roles, stoichiometry, and RDF share weight."""

    struct_mean: torch.Tensor
    struct_std: torch.Tensor
    uma_mean: torch.Tensor | None = None
    uma_std: torch.Tensor | None = None

    @classmethod
    def fit(
        cls,
        struct_feat: torch.Tensor,
        uma_feat: torch.Tensor | None = None,
    ) -> "GraphWhitener":
        s_mean = struct_feat.float().mean(dim=0)
        s_std = struct_feat.float().std(dim=0, unbiased=False).clamp_min(1e-4)
        u_mean = u_std = None
        if uma_feat is not None:
            u_mean = uma_feat.float().mean(dim=0)
            u_std = uma_feat.float().std(dim=0, unbiased=False).clamp_min(1e-4)
        return cls(s_mean, s_std, u_mean, u_std)

    def transform(
        self,
        struct_feat: torch.Tensor,
        uma_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s = (struct_feat.float() - self.struct_mean.to(struct_feat.device)) / self.struct_std.to(
            struct_feat.device
        )
        # Split structural block into stoichiometry+scalars [112] and RDF [42]
        s_chem = torch.nn.functional.normalize(s[..., :112], dim=-1, eps=1e-6) * math.sqrt(0.25)
        s_rdf = torch.nn.functional.normalize(s[..., 112:], dim=-1, eps=1e-6) * math.sqrt(0.25)
        if uma_feat is None or self.uma_mean is None or self.uma_std is None:
            return torch.nn.functional.normalize(
                torch.cat([s_chem, s_rdf], dim=-1), dim=-1, eps=1e-6
            )
        u = (uma_feat.float() - self.uma_mean.to(uma_feat.device)) / self.uma_std.to(
            uma_feat.device
        )
        u_norm = torch.nn.functional.normalize(u, dim=-1, eps=1e-6) * math.sqrt(0.50)
        return torch.nn.functional.normalize(
            torch.cat([u_norm, s_chem, s_rdf], dim=-1), dim=-1, eps=1e-6
        )

    def state_dict(self) -> dict:
        return {
            "struct_mean": self.struct_mean.cpu(),
            "struct_std": self.struct_std.cpu(),
            "uma_mean": None if self.uma_mean is None else self.uma_mean.cpu(),
            "uma_std": None if self.uma_std is None else self.uma_std.cpu(),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "GraphWhitener":
        return cls(
            struct_mean=state["struct_mean"].float(),
            struct_std=state["struct_std"].float(),
            uma_mean=None if state.get("uma_mean") is None else state["uma_mean"].float(),
            uma_std=None if state.get("uma_std") is None else state["uma_std"].float(),
        )


def select_diverse_crystal_graphs(
    pool_indices: Sequence[int],
    graph_unit: torch.Tensor,
    energies: torch.Tensor,
    e_query: float,
    k: int,
    *,
    compat_scores: torch.Tensor | None = None,
    diversity_weight: float = 0.65,
    score_weight: float = 0.25,
) -> list[dict]:
    """Pick ``k`` crystal graphs from ``pool_indices`` without collapsing to clones.

    - Rank 0 (anchor): sharpest energy match (+ optional learned compatibility).
    - Ranks 1..k-1: greedy MaxMin farthest-point sampling in crystal-graph cosine
      distance, softly regularized by ``|E - e_query|`` (+ compatibility).
    """
    pool = [int(i) for i in pool_indices]
    if not pool or k < 1:
        return []
    m = len(pool)
    idx_t = torch.tensor(pool, dtype=torch.long)
    psi = torch.nn.functional.normalize(graph_unit[idx_t].float(), dim=-1, eps=1e-6)
    abs_de = (energies[idx_t].float() - float(e_query)).abs()
    e_scale = float(abs_de.median().item()) + 1.0
    e_pen = abs_de / max(e_scale, 1.0)

    if compat_scores is not None:
        sc = compat_scores.float().view(-1)
        if sc.numel() != m:
            raise ValueError(f"compat_scores len {sc.numel()} != pool {m}")
        sc_std = float(sc.std(unbiased=False).item())
        sc_norm = (sc - sc.mean()) / max(sc_std, 1e-4) if sc_std > 1e-6 else torch.zeros_like(sc)
    else:
        sc_norm = torch.zeros(m, dtype=torch.float32)

    # Rank 0: best energy + compatibility anchor
    anchor_util = -e_pen + (score_weight * sc_norm if compat_scores is not None else 0.0)
    first_pos = int(torch.argmax(anchor_util).item())
    chosen_pos = [first_pos]

    sim_matrix = (psi @ psi.T).clamp(-1.0, 1.0)
    dist_matrix = 1.0 - sim_matrix  # [M, M] in [0, 2]

    while len(chosen_pos) < min(int(k), m):
        min_dist_to_chosen = dist_matrix[:, chosen_pos].min(dim=1).values
        # Normalize diversity and energy penalty to comparable scales
        div_max = float(min_dist_to_chosen.max().item())
        div_term = min_dist_to_chosen / max(div_max, 1e-5)
        acq = (
            float(diversity_weight) * div_term
            - (1.0 - float(diversity_weight)) * e_pen
            + (float(score_weight) * sc_norm if compat_scores is not None else 0.0)
        )
        for pos in chosen_pos:
            acq[pos] = -1e9
        nxt = int(torch.argmax(acq).item())
        chosen_pos.append(nxt)

    anchor_psi = psi[first_pos]
    picks = []
    for rank, pos in enumerate(chosen_pos):
        cidx = pool[pos]
        cos_anchor = float(torch.dot(psi[pos], anchor_psi).item())
        min_d_prev = (
            0.0
            if rank == 0
            else float(dist_matrix[pos, chosen_pos[:rank]].min().item())
        )
        picks.append(
            {
                "pool_pos": pos,
                "neighbor_index": cidx,
                "neighbor_rank": rank,
                "abs_de_neighbor": float(abs_de[pos].item()),
                "graph_cos_to_anchor": cos_anchor,
                "graph_dist_to_anchor": 1.0 - cos_anchor,
                "min_graph_dist_to_prev": min_d_prev,
                "compat_score": float(sc_norm[pos].item()),
            }
        )
    return picks


def _project_noncompressing_displacements(
    delta_r: np.ndarray,
    frac: np.ndarray,
    cell: np.ndarray,
    *,
    close_cutoff_A: float = 1.30,
) -> np.ndarray:
    """Remove displacement components that shorten any pair closer than ``close_cutoff_A``."""
    out = np.asarray(delta_r, dtype=np.float64).copy()
    dist, vec_ij = periodic_pair_distances(frac, cell, return_vectors=True)
    iu, ju = np.triu_indices(dist.shape[0], k=1)
    close = np.isfinite(dist[iu, ju]) & (dist[iu, ju] < float(close_cutoff_A))
    if not np.any(close):
        return out
    pairs_i = iu[close]
    pairs_j = ju[close]
    # Run 2 Gauss-Seidel passes over short covalent bonds
    for _ in range(2):
        for i, j in zip(pairs_i.tolist(), pairs_j.tolist()):
            rij = vec_ij[i, j]  # r_i - r_j
            dij = float(np.linalg.norm(rij))
            if dij < 1e-8:
                continue
            u = rij / dij
            rel = float(np.dot(out[i] - out[j], u))
            if rel < 0.0:
                corr = 0.5 * (-rel) * u
                out[i] += corr
                out[j] -= corr
    return out


class UMACrystalGraphTargeter:
    """Live ``uma-s-1p2`` crystal-graph energy gradient targeter + ``l0_l1_l2`` encoder.

    Moves a neighbor crystal graph ``G_0 = (Z, F_0, L_0)`` onto the query-energy
    surface ``E_UMA(G) = e_query`` via damped Gauss-Newton / Polyak steps with
    close-pair non-compression projection and backtracking line search.
    """

    def __init__(
        self,
        checkpoint: str = "",
        device: str = "cuda",
        task_name: str = "odac",
        model_name: str = "uma-s-1p2",
    ) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device_str = device
        self.task_name = task_name
        self.model_name = model_name
        self.checkpoint_used = self._resolve_checkpoint(checkpoint)

        try:
            from fairchem.core import FAIRChemCalculator
        except ImportError:
            from fairchem.core.calculate.ase_calculator import FAIRChemCalculator
        from fairchem.core.datasets import data_list_collater
        from fairchem.core.datasets.atomic_data import AtomicData

        if self.checkpoint_used:
            from fairchem.core.units.mlip_unit import load_predict_unit

            try:
                predictor = load_predict_unit(self.checkpoint_used, device=device)
            except TypeError:
                predictor = load_predict_unit(self.checkpoint_used)
        else:
            from fairchem.core import pretrained_mlip

            predictor = pretrained_mlip.get_predict_unit(model_name, device=device)
            self.checkpoint_used = f"pretrained:{model_name}"

        self.predictor = predictor
        self.calculator = FAIRChemCalculator(predictor, task_name=task_name)
        model = predictor.model
        if hasattr(model, "module"):
            model = model.module
        self._backbone = model.backbone
        self._AtomicData = AtomicData
        self._data_list_collater = data_list_collater
        self._stress_sign: float | None = None

    @staticmethod
    def _resolve_checkpoint(explicit: str) -> str:
        candidates = [
            explicit,
            os.environ.get("UMA_CHECKPOINT", ""),
            os.environ.get("ABL16_UMA_CKPT", ""),
        ]
        pipe = os.environ.get("PIPELINE_ROOT", "")
        if pipe:
            candidates.append(str(Path(pipe) / "checkpoints" / "uma-s-1p2.pt"))
        cache = os.environ.get("FAIRCHEM_CACHE_DIR", "")
        if cache and Path(cache).is_dir():
            for hit in Path(cache).rglob("uma-s-1p2*.pt"):
                candidates.append(str(hit))
                break
        for c in candidates:
            if c and Path(c).is_file():
                return str(Path(c).resolve())
        return ""

    @staticmethod
    def _make_atoms(frac: np.ndarray, types: np.ndarray, cell: np.ndarray):
        from ase import Atoms
        from cdvae.pl_modules.encoder_uma import _prepare_atoms

        frac_mod = np.mod(np.asarray(frac, dtype=np.float64), 1.0)
        cell_arr = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        pos = frac_mod @ cell_arr
        atoms = Atoms(
            numbers=[int(z) for z in np.asarray(types).reshape(-1).tolist()],
            positions=pos,
            cell=cell_arr,
            pbc=True,
        )
        _prepare_atoms(atoms, "odac")
        return atoms

    def evaluate(
        self,
        frac: np.ndarray,
        types: np.ndarray,
        cell: np.ndarray,
        *,
        need_grads: bool = True,
    ) -> tuple[float, np.ndarray | None, np.ndarray | None]:
        """Return ``(energy_eV, forces [N,3], stress_sym [3,3])``."""
        atoms = self._make_atoms(frac, types, cell)
        atoms.calc = self.calculator
        energy = float(atoms.get_potential_energy())
        if not need_grads:
            return energy, None, None
        forces = np.asarray(atoms.get_forces(), dtype=np.float64)
        try:
            stress = np.asarray(atoms.get_stress(voigt=False), dtype=np.float64).reshape(
                3, 3
            )
            stress = 0.5 * (stress + stress.T)
        except Exception:
            stress = np.zeros((3, 3), dtype=np.float64)
        return energy, forces, stress

    def _ensure_stress_sign(
        self, frac: np.ndarray, types: np.ndarray, cell: np.ndarray, e0: float, stress0: np.ndarray
    ) -> float:
        if self._stress_sign is not None:
            return self._stress_sign
        eps = 1e-3
        tr = float(np.trace(stress0))
        vol = cell_volume(cell)
        pred = eps * vol * tr
        if abs(pred) < 1e-4:
            # Default ASE convention: stress = +1/V dE/d_strain
            return 1.0
        e_plus, _, _ = self.evaluate(frac, types, cell * (1.0 + eps), need_grads=False)
        de_fd = e_plus - e0
        self._stress_sign = 1.0 if de_fd * pred >= 0.0 else -1.0
        print(
            f"[uma_calibration] dE_fd={de_fd:+.5f} eV  V*tr(sigma)*eps={pred:+.5f} eV  "
            f"stress_sign={self._stress_sign:+.0f}",
            flush=True,
        )
        return self._stress_sign

    @torch.no_grad()
    def encode_l012_nodes(
        self,
        frac: np.ndarray,
        types: np.ndarray,
        lengths: Sequence[float],
        angles: Sequence[float],
    ) -> torch.Tensor:
        """Extract deterministic frozen ``[N, 384]`` ``l0_l1_l2`` UMA node features."""
        from cdvae.pl_modules.encoder_uma import irrep_invariants

        cell = cellpar_to_matrix(lengths, angles)
        atoms = self._make_atoms(frac, types, cell)
        self._backbone.eval()
        atomic_data = self._AtomicData.from_ase(
            atoms, task_name=self.task_name, r_edges=False
        )
        batch = self._data_list_collater([atomic_data], otf_graph=True)
        dev = torch.device(self.device_str)
        if hasattr(batch, "to"):
            batch = batch.to(dev)
        out = self._backbone.forward(batch)
        node = None
        for key in ("node_embedding", "node_emb", "atomic_embedding"):
            if key in out:
                node = out[key]
                break
        if node is None:
            raise KeyError(f"UMA backbone missing node embedding; keys={list(out.keys())}")
        feats = irrep_invariants(
            node.detach().float(), channel_dim=128, representation="l0_l1_l2"
        )
        return feats.detach().cpu()

    def target_crystal_graph(
        self,
        frac: np.ndarray,
        types: np.ndarray,
        lengths: Sequence[float],
        angles: Sequence[float],
        e_query: float,
        *,
        steps: int = 12,
        tol_eV: float = 0.20,
        max_atom_step_A: float = 0.04,
        max_strain_step: float = 0.015,
        soft_force_cap: float = 0.85,
        min_dist_floor_A: float = 0.90,
        strain_weight_A: float = 14.0,
        reencode_nodes: bool = True,
    ) -> dict:
        """Steer ``G_0 = (Z, F_0, L_0)`` onto ``E_UMA(G) ≈ e_query`` safely.

        Guarantees:
          1. ``|E_end - e_query| <= |E_start - e_query|`` (strict backtracking).
          2. ``d_min(G_end) >= min(min_dist_floor_A, d_min(G_0) - 0.03)``.
        """
        frac_cur = np.mod(np.asarray(frac, dtype=np.float64).copy(), 1.0)
        types_arr = np.asarray(types, dtype=np.int64).reshape(-1)
        cell_cur = cellpar_to_matrix(lengths, angles)
        dmin_init = float(periodic_pair_distances(frac_cur, cell_cur).min())
        safe_floor = min(float(min_dist_floor_A), dmin_init - 0.03)

        e_start, forces, stress = self.evaluate(frac_cur, types_arr, cell_cur, need_grads=True)
        e_cur = e_start
        err_cur = abs(e_cur - float(e_query))
        n_accepted = 0

        if dmin_init >= 0.65 and err_cur > float(tol_eV) and int(steps) > 0:
            for _step in range(int(steps)):
                if err_cur <= float(tol_eV):
                    break
                assert forces is not None and stress is not None
                sign_s = self._ensure_stress_sign(
                    frac_cur, types_arr, cell_cur, e_cur, stress
                )
                delta_e = e_cur - float(e_query)  # >0: descend E; <0: ascend E

                # Escape stationary minimum when ascending energy (delta_e < 0):
                # around a local minimum E(eps) ≈ E_0 + c * eps^2, one small
                # clash-free expansion probe measures curvature c and jumps
                # directly to eps* = eps_p * sqrt((e_query - E_0) / (E_p - E_0)).
                f_rms = float(np.sqrt(np.mean(forces * forces)))
                vol = cell_volume(cell_cur)
                s_norm = float(np.linalg.norm(stress) * vol)
                if delta_e < 0.0 and f_rms < 0.05 and s_norm < 0.40:
                    eps_p = 0.002
                    e_p, f_p, s_p = self.evaluate(
                        frac_cur, types_arr, cell_cur * (1.0 + eps_p), need_grads=True
                    )
                    gain = e_p - e_cur
                    if gain > 1e-5:
                        eps_star = float(
                            np.clip(
                                eps_p * math.sqrt(abs(delta_e) / gain),
                                1e-4,
                                float(max_strain_step) * 2.0,
                            )
                        )
                        cell_star = cell_cur * (1.0 + eps_star)
                        e_s, f_s, s_s = self.evaluate(
                            frac_cur, types_arr, cell_star, need_grads=True
                        )
                        if abs(e_s - float(e_query)) < err_cur - 1e-3:
                            cell_cur = cell_star
                            e_cur, forces, stress = e_s, f_s, s_s
                            err_cur = abs(e_cur - float(e_query))
                            n_accepted += 1
                            continue
                        if abs(e_p - float(e_query)) < err_cur - 1e-3:
                            cell_cur = cell_cur * (1.0 + eps_p)
                            e_cur, forces, stress = e_p, f_p, s_p
                            err_cur = abs(e_cur - float(e_query))
                            n_accepted += 1
                            continue

                # Coordinate gradient dE/dR = -forces (zero-mean to remove drift)
                grad_r = -(forces - forces.mean(axis=0, keepdims=True))
                if delta_e < 0.0:
                    # Energy ascent: damp stiff covalent bond gradients
                    norms = np.linalg.norm(grad_r, axis=1, keepdims=True).clip(min=1e-8)
                    scale = np.minimum(1.0, float(soft_force_cap) / norms)
                    grad_r = grad_r * scale

                # Symmetric strain gradient dE/d_eps = sign_s * V * stress
                grad_eps = sign_s * vol * stress

                # Damped Gauss-Newton / Polyak step for E(G + dG) = e_query
                w_eps = float(strain_weight_A)
                denom = (
                    float(np.sum(grad_r * grad_r))
                    + (w_eps * w_eps) * float(np.sum(grad_eps * grad_eps))
                    + 2.0
                )
                alpha = -delta_e / denom

                step_r = alpha * grad_r
                atom_norms = np.linalg.norm(step_r, axis=1, keepdims=True).clip(min=1e-8)
                step_r = step_r * np.minimum(1.0, float(max_atom_step_A) / atom_norms)
                if delta_e < 0.0:
                    step_r = _project_noncompressing_displacements(
                        step_r, frac_cur, cell_cur, close_cutoff_A=1.30
                    )

                step_eps = np.clip(
                    alpha * (w_eps * w_eps) * grad_eps,
                    -float(max_strain_step),
                    float(max_strain_step),
                )
                step_eps = 0.5 * (step_eps + step_eps.T)

                accepted = False
                pos_cur = frac_cur @ cell_cur
                for backtrack in (1.0, 0.5, 0.25, 0.1):
                    cell_try = cell_cur @ (np.eye(3) + backtrack * step_eps)
                    lengths_try, angles_try = matrix_to_cellpar(cell_try)
                    if (
                        np.any(lengths_try < 2.0)
                        or np.any(lengths_try > 180.0)
                        or np.any(angles_try < 40.0)
                        or np.any(angles_try > 140.0)
                    ):
                        continue
                    pos_try = pos_cur + backtrack * step_r
                    if delta_e < 0.0:
                        dr_try = _project_noncompressing_displacements(
                            pos_try - pos_cur, frac_cur, cell_cur, close_cutoff_A=1.25
                        )
                        pos_try = pos_cur + dr_try
                    frac_try = np.mod(pos_try @ np.linalg.inv(cell_try), 1.0)
                    dmin_try = float(periodic_pair_distances(frac_try, cell_try).min())
                    if dmin_try < safe_floor:
                        continue
                    need_g = _step + 1 < int(steps)
                    e_try, f_try, s_try = self.evaluate(
                        frac_try, types_arr, cell_try, need_grads=need_g
                    )
                    err_try = abs(e_try - float(e_query))
                    if np.isfinite(e_try) and err_try < err_cur - 1e-3:
                        frac_cur = frac_try
                        cell_cur = cell_try
                        e_cur = e_try
                        err_cur = err_try
                        forces, stress = f_try, s_try
                        n_accepted += 1
                        accepted = True
                        break
                if not accepted:
                    break

        lengths_end, angles_end = matrix_to_cellpar(cell_cur)
        dmin_end = float(periodic_pair_distances(frac_cur, cell_cur).min())
        uma_nodes = None
        if reencode_nodes:
            uma_nodes = self.encode_l012_nodes(
                frac_cur, types_arr, lengths_end, angles_end
            )
        return {
            "frac_coords": frac_cur.astype(np.float32),
            "lengths": lengths_end.astype(np.float32),
            "angles": angles_end.astype(np.float32),
            "uma_node_features": uma_nodes,
            "e_uma_start": float(e_start),
            "e_uma_end": float(e_cur),
            "abs_err_start": abs(float(e_start) - float(e_query)),
            "abs_err_end": abs(float(e_cur) - float(e_query)),
            "dmin_start": dmin_init,
            "dmin_end": dmin_end,
            "n_accepted_steps": int(n_accepted),
        }
