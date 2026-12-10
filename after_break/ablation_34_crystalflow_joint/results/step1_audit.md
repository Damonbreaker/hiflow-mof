# Step 1 audit (read-only)

## A. SHCF code / training-pair contract

* node atom-type feature: `nn.Embedding(101, hidden) on integer Z (categorical, hard lookup)`
* outputs: vel head returns ONE scalar per directed pair -> (B,N,3) coordinates only; no type head
* training pair: **(noisy_relaxed -> relaxed)  i.e. synthetic strain of the ARC geometry; NOT (PORMake -> relaxed)**; PORMake used in pairs: `False`; `make_x0` touches z: `False`
* paper SHCF recipe (`ablation_32_abl_no_strain_prior`): `--shift-sigma 0 --max-rot-deg 0 --p-clean-internal 0 --sigma-local-max 0.12 --center-cfm` -> x0 = x1 + zero-mean jitter sigma~U(0,0.12 A) per chunk, NO rotation / rigid shift, centred L_cfm -> pure internal-strain denoiser of ARC geometry
* runtime probe: {'network_z_equals_batch_z': True, 'atom_emb_rows': 101, 'n_params': 25281}

## B. ARC-MOF train split, seeded random sample (n=2000/2000)

| quantity | value |
|---|---|
| MOFs containing a member of M2+ {Zn,Cu,Co,Ni,Mg,Mn,Cd} | 77.3% |
| share of metal atoms in M2+ {Zn,Cu,Co,Ni,Mg,Mn,Cd} | 86.4% (members {'Zn': 0.4589, 'Cu': 0.3932, 'Co': 0.0046, 'Ni': 0.0005, 'Mg': 0.0, 'Mn': 0.0005, 'Cd': 0.0066}) |
| MOFs containing a member of M3+ {Fe,Al,Cr,V,Sc,In} | 22.7% |
| share of metal atoms in M3+ {Fe,Al,Cr,V,Sc,In} | 13.6% (members {'Fe': 0.0856, 'Al': 0.0, 'Cr': 0.0, 'V': 0.0501, 'Sc': 0.0, 'In': 0.0}) |
| metals outside both families (MOFs / metal atoms) | 0.0% / 0.0% |
| MOFs with any exchangeable metal | 100.0% |
| terminal -H/-F/-Cl/-Br ON CARBON: fraction of atoms (pooled / per-MOF median) | 28.46% / 27.76% |
| ... composition | {'H': 0.96374, 'F': 0.01911, 'Cl': 0.01365, 'Br': 0.00351}; MOFs with a terminal halogen on C: 16.7% |
| terminal H/X on a heteroatom (O-H, N-H, M-X; PINNED) | 1.16% ({'N': 0.6621, 'O': 0.3379}) |
| ALL mutable atoms (valence_masked): pooled / median / p90 | 31.27% / 30.77% / 39.07% |
| metal elements by atom share | {'Zn': 0.4589, 'Cu': 0.3932, 'Fe': 0.0856, 'V': 0.0501, 'Cd': 0.0066, 'Co': 0.0046, 'Ni': 0.0005, 'Mn': 0.0005} |
| SHCF coverage | {'n_structures_with_sbu': 2000, 'metal_atoms_single_atom_SBU(not_flowed_by_SHCF)': 0.5074, 'metal_atoms_in_flowed_chunks': 0.4926, 'metal_atoms_in_oversized_chunks(>40)': 0.0, 'mutable_atoms_reachable_by_SHCF_chunks': 0.541, 'note': 'a joint (A,X) stage must also include n==1 metals (--include-single-metals) or those metal sites can never be swapped'} |

## B. strictly-novel PORMake builds (shared_cache; 10161 available locally), seeded sample n=600

| quantity | value |
|---|---|
| MOFs containing a member of M2+ {Zn,Cu,Co,Ni,Mg,Mn,Cd} | 76.7% |
| share of metal atoms in M2+ {Zn,Cu,Co,Ni,Mg,Mn,Cd} | 91.1% (members {'Zn': 0.4789, 'Cu': 0.3436, 'Co': 0.0871, 'Ni': 0.001, 'Mg': 0.0, 'Mn': 0.0, 'Cd': 0.001}) |
| MOFs containing a member of M3+ {Fe,Al,Cr,V,Sc,In} | 23.3% |
| share of metal atoms in M3+ {Fe,Al,Cr,V,Sc,In} | 8.8% (members {'Fe': 0.0885, 'Al': 0.0, 'Cr': 0.0, 'V': 0.0, 'Sc': 0.0, 'In': 0.0}) |
| metals outside both families (MOFs / metal atoms) | 0.0% / 0.0% |
| MOFs with any exchangeable metal | 100.0% |
| terminal -H/-F/-Cl/-Br ON CARBON: fraction of atoms (pooled / per-MOF median) | 27.29% / 27.59% |
| ... composition | {'H': 0.99983, 'F': 0.00017, 'Cl': 0.0, 'Br': 0.0}; MOFs with a terminal halogen on C: 0.2% |
| terminal H/X on a heteroatom (O-H, N-H, M-X; PINNED) | 0.05% ({'N': 0.8525, 'O': 0.1475}) |
| ALL mutable atoms (valence_masked): pooled / median / p90 | 30.68% / 31.03% / 37.15% |
| metal elements by atom share | {'Zn': 0.4789, 'Cu': 0.3436, 'Fe': 0.0885, 'Co': 0.0871, 'Ni': 0.001, 'Cd': 0.001} |
| SHCF coverage | {'n_structures_with_sbu': 600, 'metal_atoms_single_atom_SBU(not_flowed_by_SHCF)': 0.5093, 'metal_atoms_in_flowed_chunks': 0.4907, 'metal_atoms_in_oversized_chunks(>40)': 0.0, 'mutable_atoms_reachable_by_SHCF_chunks': 0.7608, 'note': 'a joint (A,X) stage must also include n==1 metals (--include-single-metals) or those metal sites can never be swapped'} |

## B. first 60 of the seeded novel sample (proxy panel size)

| quantity | value |
|---|---|
| MOFs containing a member of M2+ {Zn,Cu,Co,Ni,Mg,Mn,Cd} | 76.7% |
| share of metal atoms in M2+ {Zn,Cu,Co,Ni,Mg,Mn,Cd} | 88.9% (members {'Zn': 0.6059, 'Cu': 0.1995, 'Co': 0.0739, 'Ni': 0.0099, 'Mg': 0.0, 'Mn': 0.0, 'Cd': 0.0}) |
| MOFs containing a member of M3+ {Fe,Al,Cr,V,Sc,In} | 23.3% |
| share of metal atoms in M3+ {Fe,Al,Cr,V,Sc,In} | 11.1% (members {'Fe': 0.1108, 'Al': 0.0, 'Cr': 0.0, 'V': 0.0, 'Sc': 0.0, 'In': 0.0}) |
| metals outside both families (MOFs / metal atoms) | 0.0% / 0.0% |
| MOFs with any exchangeable metal | 100.0% |
| terminal -H/-F/-Cl/-Br ON CARBON: fraction of atoms (pooled / per-MOF median) | 27.65% / 27.36% |
| ... composition | {'H': 1.0, 'F': 0.0, 'Cl': 0.0, 'Br': 0.0}; MOFs with a terminal halogen on C: 0.0% |
| terminal H/X on a heteroatom (O-H, N-H, M-X; PINNED) | 0.01% ({'O': 1.0}) |
| ALL mutable atoms (valence_masked): pooled / median / p90 | 31.12% / 31.07% / 35.75% |
| metal elements by atom share | {'Zn': 0.6059, 'Cu': 0.1995, 'Fe': 0.1108, 'Co': 0.0739, 'Ni': 0.0099} |
| SHCF coverage | {'n_structures_with_sbu': 60, 'metal_atoms_single_atom_SBU(not_flowed_by_SHCF)': 0.64, 'metal_atoms_in_flowed_chunks': 0.36, 'metal_atoms_in_oversized_chunks(>40)': 0.0, 'mutable_atoms_reachable_by_SHCF_chunks': 0.788, 'note': 'a joint (A,X) stage must also include n==1 metals (--include-single-metals) or those metal sites can never be swapped'} |

protected files unchanged: `True` (8 hashed)
