# Joint (A,X) go / no-go

panel n = 30; arms = {'as_assembled': 30, 'joint': 30, 'joint_unconstrained': 30, 'joint_freeze': 30}

## Stage 1: chemical integrity

| arm | n | zero-clash | median d_min | valence-viol atoms | metal-CN viol | %atoms mutated | illegal mut. | subst. geom OK |
|---|---|---|---|---|---|---|---|---|
| as_assembled | 30 | 0.8 | 1.0758429250332289 | 0.0006737385321100918 | 0.0 | - | - | - |
| joint | 30 | 0.8333333333333334 | 1.0566057196023655 | 0.001821406288445991 | 0.0 | 0.0006298276886512181 | 0 | None |
| joint_unconstrained | 30 | 0.8666666666666667 | 1.0518173432404105 | 0.0015155958908924744 | 0.0 | 0.002900255415640015 | 19 | None |
| joint_freeze | 30 | 0.8333333333333334 | 0.9845771480771159 | 0.001821406288445991 | 0.0 | 0.0 | 0 | None |

`joint` mutated atoms by input class: {'metal': 2, 'organic_backbone': 0, 'terminal_H_halogen_on_C': 0, 'terminal_on_heteroatom': 0}  (mean fraction of each class: {'metal': 0.03333333333333333, 'organic_backbone': 0.0, 'terminal_H_halogen_on_C': 0.0, 'terminal_on_heteroatom': 0.0})

`joint_unconstrained` mutated atoms by input class: {'metal': 0, 'organic_backbone': 19, 'terminal_H_halogen_on_C': 0, 'terminal_on_heteroatom': 0}  (mean fraction of each class: {'metal': 0.0, 'organic_backbone': 0.004039586755442012, 'terminal_H_halogen_on_C': 0.0, 'terminal_on_heteroatom': 0.0})

`joint_freeze` mutated atoms by input class: {'metal': 0, 'organic_backbone': 0, 'terminal_H_halogen_on_C': 0, 'terminal_on_heteroatom': 0}  (mean fraction of each class: {'metal': 0.0, 'organic_backbone': 0.0, 'terminal_H_halogen_on_C': 0.0, 'terminal_on_heteroatom': 0.0})

## Stage 2: UMA

{'status': 'skipped'}

## Stage 3: OOF property (folds 3,4)

{
 "status": "unavailable",
 "reason": "surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)"
}

## Gates / verdict

### joint: **INCONCLUSIVE (UMA / property stages unavailable or incomplete)**
* C1_chemical_integrity: pass=True  {'clash_free': [0.8333333333333334, 0.8], 'valence_viol': [0.001821406288445991, 0.0006737385321100918], 'metal_cn_viol': [0.0, 0.0]}
* C2_mutation_legality: pass=True  {'illegal_total': 0, 'backbone_or_hetero_mutations': 0, 'substituent_geom_ok_rate': None, 'frac_atoms_mutated': 0.0006298276886512181}
* U1_beats_pormake: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U2_vs_shcf: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U3_bonds_and_convergence: pass=None  {'reason': 'UMA stage not run / unavailable'}
* P1_oof_property: pass=None  {'reason': 'surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)'}
### joint_unconstrained: **INCONCLUSIVE (UMA / property stages unavailable or incomplete)**
* C1_chemical_integrity: pass=True  {'clash_free': [0.8666666666666667, 0.8], 'valence_viol': [0.0015155958908924744, 0.0006737385321100918], 'metal_cn_viol': [0.0, 0.0]}
* C2_mutation_legality: pass=True  {'note': 'unconstrained arm: legality violations reported, not gated', 'backbone_or_hetero_mutations': 19, 'illegal_total': 19, 'frac_atoms_mutated': 0.002900255415640015}
* U1_beats_pormake: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U2_vs_shcf: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U3_bonds_and_convergence: pass=None  {'reason': 'UMA stage not run / unavailable'}
* P1_oof_property: pass=None  {'reason': 'surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)'}
### joint_freeze: **INCONCLUSIVE (UMA / property stages unavailable or incomplete)**
* C1_chemical_integrity: pass=True  {'clash_free': [0.8333333333333334, 0.8], 'valence_viol': [0.001821406288445991, 0.0006737385321100918], 'metal_cn_viol': [0.0, 0.0]}
* C2_mutation_legality: pass=True  {'illegal_total': 0, 'backbone_or_hetero_mutations': 0, 'substituent_geom_ok_rate': None, 'frac_atoms_mutated': 0.0}
* U1_beats_pormake: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U2_vs_shcf: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U3_bonds_and_convergence: pass=None  {'reason': 'UMA stage not run / unavailable'}
* P1_oof_property: pass=None  {'reason': 'surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)'}

protected files unchanged: `True`