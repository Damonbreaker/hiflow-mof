"""Mean-pool the training UMA cache and record each crystal's nearest neighbor.

The neighbor is the other training crystal with the closest total energy.
``--exclude-same-mof`` also drops every frame of the query framework, which
is the training pair that matches a MOF-disjoint test query. The table is
what Stage 2 reads; it does not modify the embedding files.

    python after_break/scripts/build_jepa_neighbor_table.py \
        --data-root "$ODAC_DATA_ROOT" \
        --train-embeddings "$JOINT_UMA_EMBED_TRAIN" \
        --output after_break/ablation_11_cross_mof/neighbor_table.pt \
        --exclude-same-mof
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from after_break.jepa_prior import assemble_neighbor_table
from after_break.property_cloud import build_payload


def _load_embeddings(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    embeddings = payload.get("node_embeddings")
    material_ids = payload.get("material_ids")
    if embeddings is None or material_ids is None:
        raise SystemExit(f"{path} needs node_embeddings and material_ids")
    return {
        str(material_id): torch.as_tensor(embedding, dtype=torch.float32)
        for material_id, embedding in zip(material_ids, embeddings, strict=True)
    }


def _split_payload(cache_path: Path) -> dict:
    if not cache_path.is_file():
        raise SystemExit(f"missing crystal cache: {cache_path}")
    cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    return build_payload(cached)


def _attach_mof_names(payload: dict, csv_path: Path) -> None:
    import pandas as pd

    if not csv_path.is_file():
        raise SystemExit(f"missing {csv_path}")
    frame = pd.read_csv(csv_path, usecols=["material_id", "mof_name"])
    mapping = {
        str(material_id): str(mof_name)
        for material_id, mof_name in zip(frame["material_id"], frame["mof_name"])
    }
    names = []
    missing = []
    for material_id in payload["material_ids"]:
        name = mapping.get(str(material_id))
        if name is None:
            missing.append(str(material_id))
        else:
            names.append(name)
    if missing:
        raise SystemExit(
            f"{csv_path} has no mof_name for {len(missing)} crystals, e.g. {missing[:3]}"
        )
    payload["mof_name"] = names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-embeddings", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument(
        "--exclude-same-mof",
        action="store_true",
        help="Neighbor must come from a different mof_name.",
    )
    args = parser.parse_args()

    root = Path(args.data_root)
    train = _split_payload(root / "train.pt")
    val = _split_payload(root / "val.pt")
    test = _split_payload(root / "test.pt")
    if args.exclude_same_mof:
        for split, payload in (("train", train), ("val", val), ("test", test)):
            _attach_mof_names(payload, root / f"{split}.csv")
    embeddings = _load_embeddings(Path(args.train_embeddings))
    try:
        table = assemble_neighbor_table(
            train,
            val,
            test,
            embeddings,
            chunk=int(args.chunk),
            exclude_same_mof=bool(args.exclude_same_mof),
        )
    except (KeyError, ValueError) as error:
        raise SystemExit(str(error)) from error
    train_ids = table["train_ids"]
    by_id = {
        material_id: int(index)
        for material_id, index in zip(table["query_ids"], table["query_neighbor"].tolist())
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(table, out)
    train_rows = torch.tensor([by_id[material_id] for material_id in train_ids], dtype=torch.long)
    train_energy = table["train_energy"]
    if (train_rows == torch.arange(len(train_ids))).any():
        raise SystemExit("a training crystal was paired with itself")
    delta_n = train["num_atoms"].long()[train_rows] - train["num_atoms"].long()
    gap = (train_energy[train_rows] - train_energy).abs()
    print(
        f"wrote {out}  train={len(train_ids)}  queries={len(table['query_ids'])}  "
        f"pool={tuple(table['train_pool'].shape)}  "
        f"sum={tuple(table['train_sum'].shape)}  "
        f"exclude_same_mof={bool(args.exclude_same_mof)}"
    )
    print(
        f"train neighbor |ΔE| median={float(gap.median()):.4f}  "
        f"neighbor_N-true_N min={int(delta_n.min())} max={int(delta_n.max())}  "
        f"MAE={float(delta_n.abs().float().mean()):.3f}  "
        f"same N={(delta_n == 0).sum().item()}/{len(train_ids)}"
    )
    if args.exclude_same_mof:
        train_mof = [str(name) for name in train["mof_name"]]
        same_mof = sum(
            train_mof[int(row)] == train_mof[index]
            for index, row in enumerate(train_rows.tolist())
        )
        if same_mof:
            raise SystemExit(f"{same_mof} training neighbors share the query mof_name")
        print(f"training neighbors from the same mof_name: {same_mof}")


if __name__ == "__main__":
    main()
