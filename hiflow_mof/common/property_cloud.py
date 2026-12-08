"""Train-set retrieval cloud for RetFlow neighbour starts.

Default key is total energy (Ablation 6/7). Ablation 26 adds optional
**recipe** fields (topology / metal / linker) so neighbours can be matched
like LEMO/PORMAKE templates instead of energy alone.
"""

from __future__ import annotations

from pathlib import Path

import torch

from hiflow_mof.common.type_align import align_types_to_target

# lattice_bridge pulls diffcsp; only needed for PropertyCloud blend helpers.
# Keep import lazy so Ab27/Ab31 `from after_break.property_cloud import recipe_distance` works.


def _linker_jaccard(a: str, b: str) -> float:
    sa = {x for x in str(a).split("|") if x and x != "none"}
    sb = {x for x in str(b).split("|") if x and x != "none"}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def recipe_distance(
    topo_q: str,
    metal_q: str,
    linker_q: str,
    topo_j: str,
    metal_j: str,
    linker_j: str,
    dy: float = 0.0,
    dn: float = 0.0,
    w_topo: float = 100.0,
    w_metal: float = 10.0,
    w_linker: float = 5.0,
    w_y: float = 0.01,
    w_n: float = 0.001,
) -> float:
    """Lower is better. Topology mismatch dominates (LEMO/PORMAKE prior)."""
    return (
        w_topo * float(str(topo_q) != str(topo_j))
        + w_metal * float(str(metal_q) != str(metal_j))
        + w_linker * (1.0 - _linker_jaccard(linker_q, linker_j))
        + w_y * abs(float(dy))
        + w_n * abs(float(dn))
    )


class PropertyCloud:
    """Nearest crystals by ``|energy_total - query|``, optionally at a fixed N.

    When the payload includes ``topology`` / ``metal_key`` / ``linker_set``,
    ``nearest_recipe_diverse`` retrieves LEMO-style reticular neighbours.
    """

    def __init__(self, payload: dict) -> None:
        self.material_ids = [str(x) for x in payload["material_ids"]]
        self.energy = payload["energy_total"].float().cpu().view(-1)
        self.num_atoms = payload["num_atoms"].long().cpu().view(-1)
        self.lengths = payload["lengths"].float().cpu()
        self.angles = payload["angles"].float().cpu()
        self.atom_types = payload["atom_types"].long().cpu()
        self.frac_coords = payload["frac_coords"].float().cpu()
        self.offsets = payload["offsets"].long().cpu()
        raw_names = payload.get("mof_name")
        self.mof_names = None if raw_names is None else [str(name) for name in raw_names]
        if self.mof_names is not None and len(self.mof_names) != len(self.material_ids):
            raise ValueError("property cloud mof_name and material_ids differ in length")
        if self.energy.numel() != len(self.material_ids):
            raise ValueError("property cloud energy and material_ids differ in length")
        n = len(self.material_ids)
        self.topology = [str(x) for x in payload.get("topology", [""] * n)]
        self.metal_key = [str(x) for x in payload.get("metal_key", [""] * n)]
        self.linker_set = [str(x) for x in payload.get("linker_set", [""] * n)]
        if len(self.topology) != n or len(self.metal_key) != n or len(self.linker_set) != n:
            raise ValueError("recipe fields must match material_ids length")
        self.has_recipe = any(self.topology) or any(self.metal_key) or any(self.linker_set)
        self._by_n: dict[int, torch.Tensor] = {}
        for n_atoms in torch.unique(self.num_atoms).tolist():
            self._by_n[int(n_atoms)] = (self.num_atoms == int(n_atoms)).nonzero(as_tuple=False).view(-1)
        self._by_id = {mid: i for i, mid in enumerate(self.material_ids)}

    @classmethod
    def load(cls, path: str | Path) -> "PropertyCloud":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(payload)

    def __len__(self) -> int:
        return len(self.material_ids)

    def geometry(self, index: int) -> dict[str, torch.Tensor]:
        start = int(self.offsets[index])
        stop = int(self.offsets[index + 1])
        return {
            "material_id": self.material_ids[index],
            "energy_total": self.energy[index],
            "num_atoms": self.num_atoms[index],
            "lengths": self.lengths[index],
            "angles": self.angles[index],
            "atom_types": self.atom_types[start:stop],
            "frac_coords": self.frac_coords[start:stop],
        }

    def nearest(
        self,
        energy: float,
        k: int,
        num_atoms: int | None = None,
        exclude_id: str | None = None,
        exclude_group: str | None = None,
        group_fn=None,
    ) -> list[int]:
        """Indices of the ``k`` closest crystals. Same-N when ``num_atoms`` is set.

        ``exclude_group`` (Ablation 20) drops every crystal whose MOF name, mapped
        through ``group_fn`` (identity by default; ``families.parent_id`` for the
        whole family), equals that of ``exclude_group``. Frames of the target's own
        MOF share its label and nearly its geometry, so leaving them in makes
        training starts trivially close to the target and unlike generation.
        """
        if k < 1:
            raise ValueError("k must be positive")
        if num_atoms is None:
            idx = torch.arange(len(self.material_ids))
        else:
            idx = self._by_n.get(int(num_atoms))
            if idx is None or idx.numel() == 0:
                return []
        distance = (self.energy[idx] - float(energy)).abs()
        if exclude_id:
            banned = torch.tensor(
                [self.material_ids[int(i)] == str(exclude_id) for i in idx.tolist()],
                dtype=torch.bool,
            )
            distance = distance.masked_fill(banned, float("inf"))
        if exclude_group is not None:
            if self.mof_names is None:
                raise RuntimeError("exclude_group needs a cloud built with mof_name")
            key = (lambda name: name) if group_fn is None else group_fn
            target = key(str(exclude_group))
            banned = torch.tensor(
                [key(self.mof_names[int(i)]) == target for i in idx.tolist()],
                dtype=torch.bool,
            )
            distance = distance.masked_fill(banned, float("inf"))
        available = int(torch.isfinite(distance).sum())
        if available == 0:
            return []
        picked = torch.topk(distance, min(k, available), largest=False).indices
        return [int(i) for i in idx[picked].tolist()]

    def energy_pool(
        self,
        energy: float,
        pool_size: int,
        num_atoms: int | None = None,
        exclude_id: str | None = None,
    ) -> list[int]:
        """Up to ``pool_size`` same-property (energy) candidates, nearest first.

        Same-N when ``num_atoms`` is set. ``exclude_id`` drops that crystal when
        set; leave it ``None`` to keep the true crystal in the pool when it is
        already in the cloud.
        """
        if pool_size < 1:
            raise ValueError("pool_size must be positive")
        return self.nearest(
            energy,
            pool_size,
            num_atoms=num_atoms,
            exclude_id=exclude_id,
        )

    def sample_from_pool(
        self,
        energy: float,
        n_draw: int,
        pool_size: int,
        num_atoms: int | None = None,
        exclude_id: str | None = None,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Uniform sample of ``n_draw`` indices from ``energy_pool`` (no replace)."""
        if n_draw < 1:
            raise ValueError("n_draw must be positive")
        pool = self.energy_pool(
            energy, pool_size, num_atoms=num_atoms, exclude_id=exclude_id
        )
        if not pool:
            return []
        if len(pool) <= n_draw:
            return list(pool)
        order = torch.randperm(len(pool), generator=generator).tolist()
        return [pool[i] for i in order[:n_draw]]

    def nearest_diverse(
        self,
        energy: float,
        k: int,
        query_mof: str,
        num_atoms: int | None = None,
        n_tol: int = 0,
        group_fn=None,
    ) -> list[int]:
        """``k`` closest crystals from ``k`` different MOFs, none equal to ``query_mof``.

        Another frame of the query framework is not a neighbor. Two hits are
        not allowed to be two frames of one other framework either.

        Ablation 20 additions (all default to the Ablation 7 behaviour):
        ``num_atoms``/``n_tol`` keep only crystals with ``|N - num_atoms| <= n_tol``
        (an intensive property says nothing about cell size, so the query
        carries the atom budget); ``group_fn`` maps a MOF name to a family id so
        that, with ``group_fn=families.parent_id``, no hit shares a parent with
        the query and no two hits share a parent.
        """
        if self.mof_names is None:
            raise RuntimeError("property cloud has no mof_name")
        if k < 1:
            raise ValueError("k must be positive")
        key = (lambda name: name) if group_fn is None else group_fn
        distance = (self.energy - float(energy)).abs()
        if num_atoms is not None:
            window = (self.num_atoms - int(num_atoms)).abs() <= int(n_tol)
            distance = distance.masked_fill(~window, float("inf"))
        order = torch.argsort(distance).tolist()
        chosen: list[int] = []
        seen = {key(str(query_mof))}
        for index in order:
            if not torch.isfinite(distance[index]):
                break
            name = key(self.mof_names[index])
            if name in seen:
                continue
            seen.add(name)
            chosen.append(index)
            if len(chosen) == k:
                return chosen
        raise RuntimeError(
            f"found {len(chosen)} different MOFs for {query_mof}, need {k}"
        )

    def recipe_of(self, index: int) -> dict[str, str]:
        return {
            "topology": self.topology[index],
            "metal_key": self.metal_key[index],
            "linker_set": self.linker_set[index],
        }

    def nearest_recipe(
        self,
        topology: str,
        metal_key: str,
        linker_set: str,
        k: int,
        energy: float | None = None,
        num_atoms: int | None = None,
        n_tol: int = 0,
        exclude_id: str | None = None,
        exclude_group: str | None = None,
        group_fn=None,
    ) -> list[int]:
        """``k`` best recipe matches (optional soft ``energy`` / ``N`` terms)."""
        if not self.has_recipe:
            raise RuntimeError("cloud has no recipe fields; rebuild with build_recipe_cloud.py")
        if k < 1:
            raise ValueError("k must be positive")
        scores: list[tuple[float, int]] = []
        key = (lambda name: name) if group_fn is None else group_fn
        target_group = None if exclude_group is None else key(str(exclude_group))
        for i in range(len(self.material_ids)):
            if exclude_id is not None and self.material_ids[i] == str(exclude_id):
                continue
            if target_group is not None:
                if self.mof_names is None:
                    raise RuntimeError("exclude_group needs mof_name on the cloud")
                if key(self.mof_names[i]) == target_group:
                    continue
            n_i = int(self.num_atoms[i])
            if num_atoms is not None and abs(n_i - int(num_atoms)) > int(n_tol):
                continue
            dy = 0.0 if energy is None else float(self.energy[i] - float(energy))
            dn = 0.0 if num_atoms is None else float(n_i - int(num_atoms))
            d = recipe_distance(
                topology, metal_key, linker_set,
                self.topology[i], self.metal_key[i], self.linker_set[i],
                dy=dy, dn=dn,
            )
            scores.append((d, i))
        scores.sort(key=lambda t: (t[0], t[1]))
        return [i for _, i in scores[:k]]

    def nearest_recipe_diverse(
        self,
        topology: str,
        metal_key: str,
        linker_set: str,
        k: int,
        query_mof: str,
        energy: float | None = None,
        num_atoms: int | None = None,
        n_tol: int = 0,
        group_fn=None,
        require_same_topo: bool = False,
    ) -> list[int]:
        """``k`` recipe neighbours from ``k`` different parents/MOFs."""
        if self.mof_names is None:
            raise RuntimeError("recipe diverse retrieval needs mof_name")
        if k < 1:
            raise ValueError("k must be positive")
        key = (lambda name: name) if group_fn is None else group_fn
        scores: list[tuple[float, int]] = []
        for i in range(len(self.material_ids)):
            if require_same_topo and str(self.topology[i]) != str(topology):
                continue
            n_i = int(self.num_atoms[i])
            if num_atoms is not None and abs(n_i - int(num_atoms)) > int(n_tol):
                continue
            dy = 0.0 if energy is None else float(self.energy[i] - float(energy))
            dn = 0.0 if num_atoms is None else float(n_i - int(num_atoms))
            d = recipe_distance(
                topology, metal_key, linker_set,
                self.topology[i], self.metal_key[i], self.linker_set[i],
                dy=dy, dn=dn,
            )
            scores.append((d, i))
        scores.sort(key=lambda t: (t[0], t[1]))
        chosen: list[int] = []
        seen = {key(str(query_mof))}
        for _, index in scores:
            name = key(self.mof_names[index])
            if name in seen:
                continue
            seen.add(name)
            chosen.append(index)
            if len(chosen) == k:
                return chosen
        raise RuntimeError(
            f"found {len(chosen)} recipe-diverse hits for {query_mof}, need {k}"
        )


def build_payload(cached_data: list, prop_key: str = "formation_energy_per_atom") -> dict:
    """Stack a CrystalFlow ``train.pt`` cache into cloud tensors."""
    ids: list[str] = []
    energies: list[float] = []
    counts: list[int] = []
    lengths: list[torch.Tensor] = []
    angles: list[torch.Tensor] = []
    types: list[torch.Tensor] = []
    fracs: list[torch.Tensor] = []
    for row in cached_data:
        frac, atom_types, length, angle, _, _, num_atoms, _ = row["graph_arrays"]
        n = int(num_atoms)
        if prop_key not in row:
            raise KeyError(f"cached crystal {row.get('mp_id')} has no {prop_key}")
        ids.append(str(row["mp_id"]))
        energies.append(float(row[prop_key]) * n)
        counts.append(n)
        lengths.append(torch.as_tensor(length, dtype=torch.float32).view(3))
        angles.append(torch.as_tensor(angle, dtype=torch.float32).view(3))
        types.append(torch.as_tensor(atom_types, dtype=torch.long).view(-1))
        fracs.append(torch.as_tensor(frac, dtype=torch.float32).view(-1, 3))
        if types[-1].numel() != n or fracs[-1].shape[0] != n:
            raise ValueError(f"{ids[-1]} graph size {types[-1].numel()} != num_atoms {n}")
    offsets = torch.zeros(len(ids) + 1, dtype=torch.long)
    if counts:
        offsets[1:] = torch.tensor(counts, dtype=torch.long).cumsum(0)
    return {
        "material_ids": ids,
        "energy_total": torch.tensor(energies, dtype=torch.float32),
        "num_atoms": torch.tensor(counts, dtype=torch.long),
        "lengths": torch.stack(lengths) if lengths else torch.zeros(0, 3),
        "angles": torch.stack(angles) if angles else torch.zeros(0, 3),
        "atom_types": torch.cat(types) if types else torch.zeros(0, dtype=torch.long),
        "frac_coords": torch.cat(fracs) if fracs else torch.zeros(0, 3),
        "offsets": offsets,
        "prop_key": prop_key,
    }


def blend_start(
    flow,
    pred_types: torch.Tensor,
    pred_lengths: torch.Tensor,
    pred_angles: torch.Tensor,
    true_types: torch.Tensor,
    true_lengths: torch.Tensor,
    true_angles: torch.Tensor,
    true_frac: torch.Tensor,
    neighbor_weight: float,
    type_weight: float | None = None,
    lattice_weight: float | None = None,
) -> dict[str, torch.Tensor]:
    """60/40 start: ``neighbor_weight`` on the retrieved crystal, the rest on Stage 2.

    Coordinates are the retrieved crystal's fractional coordinates. Composition
    is blended in the flow's type-feature space after slot-alignment. Lattice
    parameters (lengths and angles) are blended, then converted to the polar
    representation the flow trains on.

    ``type_weight`` / ``lattice_weight`` (blending sweep) override the weight of
    the composition and of the lattice separately; ``None`` keeps ``neighbor_weight``
    for both, which is the published Ablation 7 behaviour.
    """
    if not 0.0 <= neighbor_weight <= 1.0:
        raise ValueError(f"neighbor_weight must be in [0, 1], got {neighbor_weight}")
    for name, w in (("type_weight", type_weight), ("lattice_weight", lattice_weight)):
        if w is not None and not 0.0 <= float(w) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {w}")
    n = int(true_types.numel())
    counts = torch.tensor([n], device=pred_types.device, dtype=torch.long)
    aligned = align_types_to_target(pred_types, true_types.to(pred_types.device), counts)
    weight = float(neighbor_weight)
    w_type = weight if type_weight is None else float(type_weight)
    w_lat = weight if lattice_weight is None else float(lattice_weight)
    pred_lengths = pred_lengths.reshape(3)
    pred_angles = pred_angles.reshape(3)
    true_lengths = true_lengths.reshape(3).to(device=pred_lengths.device, dtype=pred_lengths.dtype)
    true_angles = true_angles.reshape(3).to(device=pred_lengths.device, dtype=pred_lengths.dtype)
    type_features = (
        w_type * flow.type_encoding(true_types.to(pred_types.device)).float()
        + (1.0 - w_type) * flow.type_encoding(aligned).float()
    )
    device = pred_lengths.device
    dtype = pred_lengths.dtype
    lengths = w_lat * true_lengths + (1.0 - w_lat) * pred_lengths
    angles = w_lat * true_angles + (1.0 - w_lat) * pred_angles
    from aligned_pipeline.lattice_bridge import physical_lattice_to_flow_polar

    lattice = physical_lattice_to_flow_polar(lengths.view(1, 3), angles.view(1, 3))
    return {
        "atom_types": true_types.to(pred_types.device),
        "type_features": type_features,
        "frac_coords": true_frac.to(device=device, dtype=dtype),
        "lengths": lattice.lengths.view(3),
        "angles": lattice.angles.view(3),
        "lattice_mat": lattice.lattice_mat.view(3, 3),
        "lattice_polar": lattice.lattice_polar.view(6),
    }


try:
    from diffcsp.pl_data.dataset import CrystDataset  # noqa: E402
except Exception:  # ImportError / missing PROJECT_ROOT .env / etc.
    CrystDataset = object  # type: ignore[misc,assignment]


class TaggedCrystDataset(CrystDataset):
    """CrystDataset plus material id and raw total energy for the property cloud.

    Ablation 20: when the CSV has a ``has_label`` column (0/1), each item also
    carries ``prop_valid`` so the flow can send unlabeled crystals down the
    classifier-free null branch instead of feeding them an imputed value.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prop_valid = None
        self._mof_name = None
        try:
            import pandas as pd

            header = pd.read_csv(self.path, nrows=0).columns
            if "has_label" in header:
                table = pd.read_csv(
                    self.path,
                    usecols=["material_id", "has_label"],
                    dtype={"material_id": str},
                )
                self._prop_valid = {
                    str(m): bool(int(v))
                    for m, v in zip(table["material_id"], table["has_label"])
                }
            if "mof_name" in header:
                table = pd.read_csv(
                    self.path,
                    usecols=["material_id", "mof_name"],
                    dtype={"material_id": str, "mof_name": str},
                )
                self._mof_name = {
                    str(m): str(n)
                    for m, n in zip(table["material_id"], table["mof_name"])
                }
        except FileNotFoundError:
            pass

    def __getitem__(self, index):
        data = super().__getitem__(index)
        row = self.cached_data[index]
        n = data.num_atoms
        n = int(n.item()) if torch.is_tensor(n) else int(n)
        data.material_id = str(row["mp_id"])
        data.energy_total = torch.tensor(
            [float(row[self.prop]) * n], dtype=torch.float32
        )
        if self._mof_name is not None:
            data.mof_name = self._mof_name.get(data.material_id, "")
        if self._prop_valid is not None:
            data.prop_valid = torch.tensor(
                [self._prop_valid.get(data.material_id, True)], dtype=torch.bool
            )
        return data
