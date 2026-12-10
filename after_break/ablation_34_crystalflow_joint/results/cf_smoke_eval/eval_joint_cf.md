# Joint (k, F, A) go / no-go (arms C / B / B+C)

panel n = 3; arms = {'as_assembled': 3, 'joint_C': 3}

## Stage 1: chemical integrity

| arm | n | zero-clash | median d_min | valence-viol atoms | metal-CN viol | %atoms mutated | illegal mut. | subst. geom OK |
|---|---|---|---|---|---|---|---|---|
| as_assembled | 3 | 0.6666666666666666 | 1.0677711663465417 | 0.0015290519877675841 | 0.0 | - | - | - |
| joint_C | 3 | 0.6666666666666666 | 1.0679656294074023 | 0.0 | 0.0 | 0.0 | 0 | None |

`joint_C` mutated atoms by input class: {'metal': 0, 'organic_backbone': 0, 'terminal_H_halogen_on_C': 0, 'terminal_on_heteroatom': 0}  (mean fraction of each class: {'metal': 0.0, 'organic_backbone': 0.0, 'terminal_H_halogen_on_C': 0.0, 'terminal_on_heteroatom': 0.0})

## Stage 2: UMA

| arm | n | F0 median [CI] | dE/atom | bond ret. | conv % | FIRE steps |
|---|---|---|---|---|---|---|
| as_assembled | 3 | 12163.75 ['10402.82', '4790447.64'] | -313.708 | 0.004 | 100.0 | 192.0 |
| joint_C | 3 | 12134.95 ['8625.68', '238885.99'] | -280.306 | 0.012 | 100.0 | 189.0 |

paired: {"joint_C_vs_as_assembled": {"n_pairs": 3, "wins": 3, "win_rate": 1.0, "median_F0_delta": -1777.141068270521, "wilcoxon_p": NaN}, "as_assembled_vs_shcf": {"n_pairs": 0, "wins": 0, "win_rate": null, "median_F0_delta": null, "wilcoxon_p": NaN}, "joint_C_vs_shcf": {"n_pairs": 0, "wins": 0, "win_rate": null, "median_F0_delta": null, "wilcoxon_p": NaN}}

## Stage 3: OOF property (folds 3,4)

{
 "status": "unavailable",
 "reason": "surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)"
}

## Gates / verdict

### joint_C: **INCONCLUSIVE (UMA / property stages unavailable or incomplete)**
* C1_chemical_integrity: pass=True  {'clash_free': [0.6666666666666666, 0.6666666666666666], 'valence_viol': [0.0, 0.0015290519877675841], 'metal_cn_viol': [0.0, 0.0]}
* C2_mutation_legality: pass=True  {'illegal_total': 0, 'backbone_or_hetero_mutations': 0, 'substituent_geom_ok_rate': None, 'frac_atoms_mutated': 0.0}
* U1_beats_pormake: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U2_vs_shcf: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U3_bonds_and_convergence: pass=None  {'reason': 'UMA stage not run / unavailable'}
* P1_oof_property: pass=None  {'reason': 'surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)'}
* C3_density_void_preserved: pass=True  {'density_ratio_median': 0.9999752362496617, 'void_delta_median': -0.0034999999999999476, 'frac_density_within_tol': 1.0, 'frac_void_within_tol': 1.0, 'tol': {'density': 0.1, 'void': 0.05}}
* L1_uma_volume_closeness: pass=None  {'reason': 'UMA volume_ratio unavailable'}

protected files unchanged: `True`

## Stage 1b: cell sanity + MC density / CO2-probe void fraction

| arm | n | density median | void median | density ratio vs PORMake | void delta | cell volume ratio | max len change % | max angle change deg |
|---|---|---|---|---|---|---|---|---|
| as_assembled | 3 | 0.39919675397459686 | 0.50925 | - | - | - | - | - |
| joint_C | 3 | 0.3992098329398995 | 0.5057499999999999 | 0.9999752362496617 | -0.0034999999999999476 | 1.0000247643635969 | 0.019623826223913454 | 0.02337871005450154 |

## Stage 2b: UMA volume_ratio (relaxed / input) closeness to 1.0

| arm | n | median volume_ratio | median abs dV | CI95 | within 2% | within 5% |
|---|---|---|---|---|---|---|
| as_assembled | 3 | 1.0382 | 0.0382 | ['0.0361', '0.0633'] | 0.00 | 0.67 |
| joint_C | 3 | 1.0354 | 0.0354 | ['0.0351', '0.0614'] | 0.00 | 0.67 |