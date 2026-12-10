#!/usr/bin/env python3
"""Single source of truth for the hyper-parameter sweeps of Ablation 7 and its joint variant.

Two kinds of sweep, because they answer different questions:

``infer``   no retraining. The trained Ablation 7 Stage-3 flow is sampled with another
            neighbour blend weight, separate composition / lattice blend weights, another
            number of retrieved neighbours k, or another number of Euler steps. Cheap
            (one generation job). Caveat: the flow was trained at w=0.6, so a different w
            at sampling time is a distribution shift; the training sweep below is the
            proper test of the blend weight.
``train``   retrain with one knob changed, on a short budget (``SW_MAX_EPOCHS``, default 60)
            and compare with the reference run at the same epoch. Families:

              s3      Ablation 7 Stage 3 (prior frozen, Stage 2 of Ablation 7 reused)
              joint   Ablation 7 joint (prior warm-started from Ablation 7 Stage 2, one loss)

Whether a validation loss may be compared with the reference depends on the knob:

* optimiser / schedule / UMA lr / REPA / joint-loss weights keep the regression target the
  same, so the validation flow loss is comparable (``comparable=True``);
* the blend weight and k change the START of the flow (hence the target), so a lower
  validation loss does NOT mean better crystals. Those runs must be judged by generation
  (``infer_sweep.pbs`` with MODEL=sweep:<family>_<name>) (``comparable=False``).

CLI (used by the PBS scripts):

    grid.py infer-names
    grid.py infer-args NAME                    -> extra generate_property_cloud.py args
    grid.py train-names FAMILY
    grid.py train-overrides FAMILY NAME        -> hydra overrides, one per line
    grid.py train-base FAMILY NAME             -> '--neighbors K --neighbor-weight W' used in training
    grid.py describe
"""
from __future__ import annotations

import sys

# ---------------------------------------------------------------------------------------
# inference-time sweep (Ablation 7 Stage 3 as published: w=0.6, k=5, 100 steps)
# ---------------------------------------------------------------------------------------
BASE_W, BASE_K, BASE_STEPS = 0.6, 5, 100

INFER: dict[str, dict] = {"flow": {"args": [], "note": "Ablation 7 as published (reference)"}}


def _tag(x: float) -> str:
    return f"{int(round(x * 10)):02d}"


for _w in (0.0, 0.2, 0.4, 0.8, 1.0):
    INFER[f"w{_tag(_w)}"] = {"args": ["--neighbor-weight", str(_w)], "note": f"both blends at {_w}"}
# separate composition (t) and lattice (l) weights
for _t in (0.2, 0.6, 1.0):
    for _l in (0.2, 0.6, 1.0):
        if (_t, _l) == (0.6, 0.6):
            continue
        INFER[f"t{_tag(_t)}_l{_tag(_l)}"] = {
            "args": ["--type-weight", str(_t), "--lattice-weight", str(_l)],
            "note": f"composition weight {_t}, lattice weight {_l}",
        }
for _k in (1, 3, 10):
    INFER[f"k{_k}"] = {"args": ["--neighbors", str(_k)], "note": f"{_k} retrieved neighbours"}
for _s in (20, 50, 200):
    INFER[f"steps{_s}"] = {"args": ["--ode-steps", str(_s)], "note": f"{_s} Euler steps"}

# ---------------------------------------------------------------------------------------
# training sweeps
# ---------------------------------------------------------------------------------------
# Keys the PBS script would otherwise set itself; the grid owns them so Hydra sees each once.
TRAIN_DEFAULTS = {
    "s3": {
        "model.property_neighbors": "5",
        "model.neighbor_weight": "0.6",
        "model.flow.decoder.uma_trainable_blocks": "2",
    },
    "joint": {
        "model.property_neighbors": "5",
        "model.neighbor_weight": "0.6",
        "model.flow.decoder.uma_trainable_blocks": "2",
        "model.prior_loss_weight": "1.0",
        "model.prior_lr": "1.0e-4",
    },
}

SCHED = {"optim.lr_scheduler.patience": "3", "optim.lr_scheduler.factor": "0.5"}
SCHED_F1 = {"model.scheduler_frequency": "1", "optim.lr_scheduler.patience": "10",
            "optim.lr_scheduler.factor": "0.5"}
MON_FLOW = {"train.monitor_metric": "val_flow_loss", "model.scheduler_monitor": "val_flow_loss"}


def _t(over: dict, comparable: bool, note: str) -> dict:
    return {"over": over, "comparable": comparable, "note": note}


TRAIN: dict[str, dict[str, dict]] = {
    "s3": {
        # same target: validation loss comparable
        "lr3e-4": _t({"optim.optimizer.lr": "3.0e-4"}, True, "Adam lr 3e-4 (reference 1e-3)"),
        "lr3e-3": _t({"optim.optimizer.lr": "3.0e-3"}, True, "Adam lr 3e-3"),
        "sched_p3": _t(SCHED, True, "plateau patience 3 steps (=15 epochs), factor 0.5; reference never decays"),
        "sched_f1": _t(SCHED_F1, True, "plateau stepped every epoch, patience 10, factor 0.5"),
        "uma_lr3e-6": _t({"model.uma_lr": "3.0e-6"}, True, "UMA block lr 3e-6 (reference 1e-5)"),
        "uma_lr3e-5": _t({"model.uma_lr": "3.0e-5"}, True, "UMA block lr 3e-5"),
        "uma_blk4": _t({"model.flow.decoder.uma_trainable_blocks": "4"}, True, "last 4 UMA blocks trainable"),
        "repa0": _t({"model.repa_weight": "0.0"}, True, "no REPA"),
        "repa3": _t({"model.repa_weight": "3.0"}, True, "REPA weight 3"),
        # start of the flow changes: judge by generation
        "w03": _t({"model.neighbor_weight": "0.3"}, False, "train blend weight 0.3"),
        "w08": _t({"model.neighbor_weight": "0.8"}, False, "train blend weight 0.8"),
        "w10": _t({"model.neighbor_weight": "1.0"}, False, "train blend weight 1.0 (pure neighbour start)"),
        "k1": _t({"model.property_neighbors": "1"}, False, "train with 1 neighbour"),
        "k3": _t({"model.property_neighbors": "3"}, False, "train with 3 neighbours"),
        "k10": _t({"model.property_neighbors": "10"}, False, "train with 10 neighbours"),
    },
    "joint": {
        "pw0": _t({"model.prior_loss_weight": "0.0"}, True, "no Stage-2 loss; prior trained only through the flow"),
        "pw01": _t({"model.prior_loss_weight": "0.1"}, True, "Stage-2 loss weight 0.1"),
        "pw03": _t({"model.prior_loss_weight": "0.3"}, True, "Stage-2 loss weight 0.3"),
        "plr3e-5": _t({"model.prior_lr": "3.0e-5"}, True, "prior lr 3e-5"),
        "plr3e-4": _t({"model.prior_lr": "3.0e-4"}, True, "prior lr 3e-4"),
        "monflow": _t(MON_FLOW, True, "early stop, checkpoint and LR schedule on val_flow_loss, not the summed loss"),
        "monflow_p3": _t({**MON_FLOW, **SCHED}, True, "monflow + plateau patience 3 steps"),
        "pw01_monflow": _t({"model.prior_loss_weight": "0.1", **MON_FLOW}, True, "weight 0.1 + monflow"),
        "w10": _t({"model.neighbor_weight": "1.0"}, False, "joint with blend weight 1.0"),
    },
}

# Runs that every training sweep is compared with at the same epoch.
REFERENCE = {
    "s3": ("ablation_7_energy_cond", "stage3_flow", "val_loss"),
    "joint": ("ablation_7_joint", "joint_flow", "val_flow_loss"),
}


def train_overrides(family: str, name: str) -> list[str]:
    cfg = {**TRAIN_DEFAULTS[family], **TRAIN[family][name]["over"]}
    return [f"{k}={v}" for k, v in cfg.items()]


def train_base(family: str, name: str) -> tuple[int, float]:
    cfg = {**TRAIN_DEFAULTS[family], **TRAIN[family][name]["over"]}
    return int(cfg["model.property_neighbors"]), float(cfg["model.neighbor_weight"])


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "infer-names":
        print(" ".join(INFER))
    elif cmd == "infer-args":
        print(" ".join(INFER[argv[1]]["args"]))
    elif cmd == "train-names":
        print(" ".join(TRAIN[argv[1]]))
    elif cmd == "train-overrides":
        print("\n".join(train_overrides(argv[1], argv[2])))
    elif cmd == "train-base":
        k, w = train_base(argv[1], argv[2])
        print(f"--neighbors {k} --neighbor-weight {w}")
    elif cmd == "describe":
        print("INFERENCE (no retraining)")
        for n, v in INFER.items():
            print(f"  {n:<12} {v['note']}")
        for fam, grid in TRAIN.items():
            print(f"TRAINING family {fam}")
            for n, v in grid.items():
                print(f"  {n:<14} {'loss-comparable' if v['comparable'] else 'judge by generation':<20} {v['note']}")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
