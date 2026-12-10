# Joint (A,X) go / no-go

panel n = 2; arms = {'as_assembled': 2, 'joint': 2}

## Stage 1: chemical integrity

| arm | n | zero-clash | median d_min | valence-viol atoms | metal-CN viol | %atoms mutated | illegal mut. | subst. geom OK |
|---|---|---|---|---|---|---|---|---|
| as_assembled | 2 | 1.0 | 1.0779010103527682 | 0.0 | 0.0 | - | - | - |
| joint | 2 | 1.0 | 1.055261490991662 | 0.0 | 0.0 | 0.0 | 0 | None |

`joint` mutated atoms by input class: {'metal': 0, 'organic_backbone': 0, 'terminal_H_halogen_on_C': 0, 'terminal_on_heteroatom': 0}  (mean fraction of each class: {'metal': 0.0, 'organic_backbone': 0.0, 'terminal_H_halogen_on_C': 0.0, 'terminal_on_heteroatom': 0.0})

## Stage 2: UMA

| arm | n | F0 median [CI] | dE/atom | bond ret. | conv % | FIRE steps |
|---|---|---|---|---|---|---|
| as_assembled | 2 | 10760.02 ['10750.17', '10769.87'] | -372.848 | 0.000 | 100.0 | 188.0 |
| joint | 2 | 14184.90 ['14132.28', '14237.53'] | -474.116 | 0.000 | 100.0 | 191.5 |

paired: {"joint_vs_as_assembled": {"n_pairs": 2, "wins": 0, "win_rate": 0.0, "median_F0_delta": 3424.8837500255813, "wilcoxon_p": NaN}, "as_assembled_vs_shcf": {"n_pairs": 0, "wins": 0, "win_rate": null, "median_F0_delta": null, "wilcoxon_p": NaN}, "joint_vs_shcf": {"n_pairs": 0, "wins": 0, "win_rate": null, "median_F0_delta": null, "wilcoxon_p": NaN}}

## Stage 3: OOF property (folds 3,4)

{
 "status": "unavailable",
 "reason": "surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)"
}

## Gates / verdict

### joint: **INCONCLUSIVE (UMA / property stages unavailable or incomplete)**
* C1_chemical_integrity: pass=True  {'clash_free': [1.0, 1.0], 'valence_viol': [0.0, 0.0], 'metal_cn_viol': [0.0, 0.0]}
* C2_mutation_legality: pass=True  {'illegal_total': 0, 'backbone_or_hetero_mutations': 0, 'substituent_geom_ok_rate': None, 'frac_atoms_mutated': 0.0}
* U1_beats_pormake: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U2_vs_shcf: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U3_bonds_and_convergence: pass=None  {'reason': 'UMA stage not run / unavailable'}
* P1_oof_property: pass=None  {'reason': 'surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)'}

protected files unchanged: `True`