# Ablation 23: which building block explains total-energy differences?

Question: when the retrieved neighbour has the same total energy as the true structure
but a different structure, is the metal cluster, the organic linker or the net topology
responsible? Answered with the Ablation-21 SBU cache and total energies only (no
adsorption labels, no GPU). Crystals containing a CO2 super-node are dropped everywhere
(`--drop-molecules`, default `CO2`).

| file | role |
|---|---|
| `block_energy.py` | the analysis (pair decomposition, held-out explanatory power, strata, recoverability) |
| `pragya/run.pbs` | CPU job, reads `ABL21_CACHE` (default `after_break/ablation_21_cg_gnn/cache`) |
| `property_blocks.py` | which ODAC property (energy/atom, CO2/H2O uptake, adsorption energies) depends on metal vs linker: held-out unique R2 per block plus a block-swap pair test (`property_blocks.json/log`) |
| `block_edit_feasibility.py` | block-additive energy RMSE and how many block replacements turn the retrieved neighbour into the target (`block_edit.json`) |
| `tests/smoke_ablation23.py` | exact-identity, CO2-drop and planted-driver checks on synthetic crystals |
| `block_energy.json`, `block_energy.log` | result of the last full run (local rebuild of the cache, same code) |

Eval subsets: `unseen_parent` (parent not in train) and `novel_structure` (additionally
metal set + linker set + topology key all absent from train). The second is the honest one:
about a third of the unseen-parent frames are near-copies of a train framework under
another name, which inflates anything that identifies a framework from (E, N).

Run: `python after_break/ablation_23_block_energy/block_energy.py --cache-dir <cache> --out block_energy.json`
or `qsub after_break/ablation_23_block_energy/pragya/run.pbs`.
