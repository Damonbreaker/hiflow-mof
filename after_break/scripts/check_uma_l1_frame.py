"""Find the (x, y, z) axis map of UMA's l=1 node channels.

The Part B vector coord head (``coord_head: vector``) reads UMA's raw l=1
channels as Cartesian vectors. This encodes a rattled, sheared crystal and a
rigidly rotated copy with the pretrained backbone and fits the signed axis
permutation S with ``l1_rot = S^T R S l1`` (equivariance). The best map should
fit to float precision and all others should fail clearly.

    python after_break/scripts/check_uma_l1_frame.py [--device cuda]

Prints the ``l1_axis_order`` / ``l1_axis_sign`` for seq_uma_flow_dng_ft.yaml.
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch
from ase.build import bulk

from after_break.uma_finetune import FineTunableUMAEncoder


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_crystal(rng: np.random.Generator):
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(2)
    atoms.numbers[rng.choice(len(atoms), 6, replace=False)] = 29
    strain = np.eye(3) + 0.08 * rng.normal(size=(3, 3))
    atoms.set_cell(atoms.cell.array @ strain, scale_atoms=True)
    atoms.rattle(stdev=0.15, seed=int(rng.integers(1 << 31)))
    return atoms


def signed_permutations():
    # S and -S give the same S^T R S, so the first sign is fixed to +1 (the
    # global sign is absorbed by the head's learned weights).
    for order in itertools.permutations(range(3)):
        for rest in itertools.product((1.0, -1.0), repeat=2):
            sign = (1.0, *rest)
            s = np.zeros((3, 3))
            s[np.arange(3), order] = sign
            yield order, sign, s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="uma-s-1p2")
    parser.add_argument("--task", default="odac")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    enc = FineTunableUMAEncoder(
        trainable_blocks=1, num_targets=384, model_name=args.model, task_name=args.task,
        node_dim=128, node_feature_dim=384, representation="l0_l1_l2", device=args.device,
    )
    enc._place_backbone(device)
    enc.grad_enabled = False
    enc.keep_l1 = True

    def l1_of(atoms) -> np.ndarray:
        with torch.no_grad():
            enc._encode_one_atoms(atoms)
        return enc.last_l1.double().cpu().numpy()  # [N, 3, C]

    rng = np.random.default_rng(args.seed)
    candidates = list(signed_permutations())
    errors = np.zeros(len(candidates))
    for trial in range(args.trials):
        atoms = test_crystal(rng)
        rot = random_rotation(rng)
        rotated = atoms.copy()
        rotated.set_cell(atoms.cell.array @ rot.T, scale_atoms=True)
        a, b = l1_of(atoms), l1_of(rotated)
        scale = np.linalg.norm(b)
        print(f"trial {trial}: N={len(atoms)}, |l1|={scale:.3g}")
        for k, (_, _, s) in enumerate(candidates):
            pred = np.einsum("ij,njc->nic", s.T @ rot @ s, a)
            errors[k] += np.linalg.norm(b - pred) / scale / args.trials

    ranked = np.argsort(errors)
    print("\nrelative error of l1_rot = S^T R S l1 (best 5 of 24 signed permutations, up to global sign)")
    for k in ranked[:5]:
        order, sign, _ = candidates[k]
        print(f"  order={list(order)} sign={list(sign)}  err={errors[k]:.2e}")
    best = ranked[0]
    order, sign, _ = candidates[best]
    ok = errors[best] < 1e-2 and errors[ranked[1]] > 10 * errors[best]
    print(
        f"\n{'OK' if ok else 'UNCLEAR'}: l1_axis_order: {list(order)}  "
        f"l1_axis_sign: {[float(s) for s in sign]}"
    )
    if not ok:
        print("No signed permutation fits cleanly; do not use coord_head=vector as is.")


if __name__ == "__main__":
    main()
