# Joint (A,X) go / no-go

panel n = 6; arms = {'as_assembled': 6, 'joint': 6, 'joint_unconstrained': 6}

## Stage 1: chemical integrity

| arm | n | zero-clash | median d_min | valence-viol atoms | metal-CN viol | %atoms mutated | illegal mut. | subst. geom OK |
|---|---|---|---|---|---|---|---|---|
| as_assembled | 6 | 0.8333333333333334 | 1.079107981851988 | 0.0 | 0.0 | - | - | - |
| joint | 6 | 0.8333333333333334 | 1.0587034358481198 | 0.0 | 0.0 | 0.0 | 0 | None |
| joint_unconstrained | 6 | 0.8333333333333334 | 1.0589838758342678 | 0.0 | 0.0 | 0.0 | 0 | None |

`joint` mutated atoms by input class: {'metal': 0, 'organic_backbone': 0, 'terminal_H_halogen_on_C': 0, 'terminal_on_heteroatom': 0}  (mean fraction of each class: {'metal': 0.0, 'organic_backbone': 0.0, 'terminal_H_halogen_on_C': 0.0, 'terminal_on_heteroatom': 0.0})

`joint_unconstrained` mutated atoms by input class: {'metal': 0, 'organic_backbone': 0, 'terminal_H_halogen_on_C': 0, 'terminal_on_heteroatom': 0}  (mean fraction of each class: {'metal': 0.0, 'organic_backbone': 0.0, 'terminal_H_halogen_on_C': 0.0, 'terminal_on_heteroatom': 0.0})

## Stage 2: UMA

{'status': 'skipped'}

## Stage 3: OOF property (folds 3,4)

{
 "status": "unavailable",
 "reason": "surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)"
}

## Gates / verdict

### joint: **INCONCLUSIVE (UMA / property stages unavailable or incomplete)**
* C1_chemical_integrity: pass=True  {'clash_free': [0.8333333333333334, 0.8333333333333334], 'valence_viol': [0.0, 0.0], 'metal_cn_viol': [0.0, 0.0]}
* C2_mutation_legality: pass=True  {'illegal_total': 0, 'backbone_or_hetero_mutations': 0, 'substituent_geom_ok_rate': None, 'frac_atoms_mutated': 0.0}
* U1_beats_pormake: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U2_vs_shcf: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U3_bonds_and_convergence: pass=None  {'reason': 'UMA stage not run / unavailable'}
* P1_oof_property: pass=None  {'reason': 'surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)'}
### joint_unconstrained: **INCONCLUSIVE (UMA / property stages unavailable or incomplete)**
* C1_chemical_integrity: pass=True  {'clash_free': [0.8333333333333334, 0.8333333333333334], 'valence_viol': [0.0, 0.0], 'metal_cn_viol': [0.0, 0.0]}
* C2_mutation_legality: pass=True  {'note': 'unconstrained arm: legality violations reported, not gated', 'backbone_or_hetero_mutations': 0, 'illegal_total': 0, 'frac_atoms_mutated': 0.0}
* U1_beats_pormake: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U2_vs_shcf: pass=None  {'reason': 'UMA stage not run / unavailable'}
* U3_bonds_and_convergence: pass=None  {'reason': 'UMA stage not run / unavailable'}
* P1_oof_property: pass=None  {'reason': 'surrogate joblib not found (None); set --surrogate / ABL30_SURROGATE (PRAGYA)'}

protected files unchanged: `True`