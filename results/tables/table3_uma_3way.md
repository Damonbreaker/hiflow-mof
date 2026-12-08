# Table 3 — UMA 8-way geometry benchmark

| Stage | F0 [eV/Å] | dE/atom [eV] | Bond retention | FIRE steps | Converged | Win rate vs pre |
|---|---|---|---|---|---|---|
| PORMake (Unrefined) | 18 [4.96, 30] | -0.186 [-0.531, -0.0668] | 1 [0.958, 1] | 222 [99.5, 376] | 78.9\% | — |
| Indep. Chunk Flow + Relief | 34 [25.3, 37.5] | -0.493 [-0.713, -0.255] | 0.979 [0.934, 1] | 201 [102, 500] | 73.7\% | 2/19 (11%) |
| w/o Halo | 18 [4.81, 29.9] | -0.121 [-0.436, -0.0575] | 0.976 [0.951, 1] | 203 [102, 474] | 73.7\% | 12/19 (63%) |
| w/o Sequential Order | 18 [4.13, 34.1] | -0.113 [-0.502, -0.0511] | 0.984 [0.956, 1] | 213 [96, 474] | 73.7\% | 11/19 (58%) |
| w/o Physics Losses | 18 [3.83, 32.1] | -0.134 [-0.489, -0.0507] | 0.992 [0.954, 1] | 205 [96.5, 474] | 73.7\% | 11/19 (58%) |
| SHCF (0.20 Å / 10°) | 21.7 [4.25, 29.9] | -0.175 [-0.496, -0.0479] | 0.984 [0.948, 1] | 199 [81, 475] | 73.7\% | 12/19 (63%) |
| SHCF (0.15 Å / 5°) | 13.3 [4.34, 25.9] | -0.143 [-0.363, -0.0642] | 0.992 [0.955, 1] | 219 [103, 474] | 73.7\% | 13/19 (68%) |
| SHCF (Ours) | 11.3 [4, 26.1] | -0.11 [-0.399, -0.0504] | 0.984 [0.958, 1] | 175 [98.5, 350] | 84.2\% | 16/19 (84%) |

## Sources

- PORMake (Unrefined) <- uma_relax_shcf:pormake
- Indep. Chunk Flow + Relief <- uma_relax_shcf:indep_flow
- w/o Halo <- uma_relax_shcf_abl_no_halo:shcf
- w/o Sequential Order <- uma_relax_shcf_abl_parallel_stages:shcf
- w/o Physics Losses <- uma_relax_shcf_abl_no_physics:shcf
- SHCF (0.20 Å / 10°) <- uma_relax_shcf_v2:shcf_rigid020
- SHCF (0.15 Å / 5°) <- uma_relax_shcf:shcf
- SHCF (Ours) <- uma_relax_shcf_abl_no_strain_prior:shcf
