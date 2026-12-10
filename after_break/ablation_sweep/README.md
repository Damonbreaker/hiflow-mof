# Hyper-parameter sweeps: Ablation 7 and Ablation 7 joint

Only compares against Ablation 7 (reference `flow`). Nothing here writes into an existing
run directory; sweep runs live in `$HYDRA_JOBS/singlerun/ab7_sweep/<family>_<name>`.

`python after_break/ablation_sweep/grid.py describe` lists every setting.

## 1. Inference sweep (no retraining, one cheap job)

Blend weight `w` (both), composition weight `t` and lattice weight `l` separately, number of
neighbours `k`, Euler steps. Run on VAL queries, choose, confirm once on TEST.

    bash after_break/ablation_sweep/pragya/submit.sh infer                       # all variants, val, 100 queries
    SPLIT=test VARIANTS="flow w08" bash after_break/ablation_sweep/pragya/submit.sh infer

Outputs `sweep_numbers.json`, `sweep_table.md`, `sweep_ranking.md` in
`<run>/sweep_<split>_q<N>/`. A variant replaces the reference only if the paired bootstrap CI of
the top-1 UMA error difference is below 0 and validity does not drop by more than 0.02.
Caveat: the flow was trained at w=0.6, so other `w` at sampling time is a distribution shift;
the training sweep below is the real test of the blend weight.

## 2. Training sweeps (short budget, `SW_MAX_EPOCHS`, default 60)

    bash .../submit.sh train s3 core            # lr3e-4 sched_p3 uma_lr3e-5 w08 w10
    bash .../submit.sh train joint core         # pw01 pw03 monflow plr3e-4
    bash .../submit.sh rank                     # validation loss at equal epoch vs the reference

* Knobs that keep the regression target (lr, schedule, UMA lr / blocks, REPA, joint loss
  weights, monitoring metric): the validation flow loss is comparable with the reference.
* Knobs that move the flow's START (blend weight, k): validation loss is NOT comparable. Judge by
  generation: `MODEL=sweep:s3_w10 SPLIT=val bash .../submit.sh infer`.
* Joint family: early stopping, checkpoint choice and plateau schedule can follow
  `val_flow_loss` (`monflow`) instead of the summed loss, which is dominated by the Stage-2 term.

Note on the reference schedule: ReduceLROnPlateau patience counts scheduler steps and the model
steps it every 5 epochs, so `patience 30` means ~150 epochs without improvement before the first
drop. Early stopping (50 epochs) fires first, so the reference never decays its learning rate.
`sched_p3` / `sched_f1` test a schedule that does. (`model.scheduler_frequency` and
`model.scheduler_monitor` are new model options; defaults reproduce earlier runs.)

New code: `property_cloud.blend_start(type_weight=, lattice_weight=)`,
`generate_property_cloud.py --type-weight --lattice-weight`.
