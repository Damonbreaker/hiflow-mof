# Ablation 32 - Physics-informed sequential halo chunk CFM

New code only; Ab27/Ab21 are imported read-only (`sbu.decompose`, `chunks.py`), Ab30/Ab31 files and checkpoints are untouched
(`train_seq_phys_cfm.py` refuses to write a file named `chunk_cfm.pt`; ckpt goes to `hydra/singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt`).

Motivation (hypotheses from reading Ab31, NOT yet confirmed by an ablation): in Ab31 `sample()` the frozen atoms are cloned *after* the
0.3 A noise is added, single-atom / small metal chunks cannot be denoised (translation-invariant net without halo), chunks are flowed
independently around fixed centroids, and the loss is velocity MSE only.

| piece | file | what it does |
|---|---|---|
| halo | `halo.py` | per chunk: atoms of other SBUs / periodic images within `r_halo=3.5 A` (ase periodic neighbour list), tagged `is_halo`; cap 96 nearest |
| net | `seq_net.py` `ChunkFlowNet` | nodes = active + halo; edges (`r_cut=4.5`) intra-chunk + chunk<->halo; E(3)-equivariant velocity (sum of scalar pair weights x unit vectors); velocity of halo/pad = exactly 0; y* via MLP + learned null embedding (CFG dropout) |
| loss/train | `seq_flow.py`, `physics.py`, `train_seq_phys_cfm.py` | x0 = rigid shift N(0, 0.15 A) + rotation <= 5 deg + zero-mean jitter with per-chunk `sigma_local ~ U(0, 0.08)` (25 % of chunks `sigma_local = 0`) on the ACTIVE chunk only; network-input halo noise 0.04 A (targets/halo velocity unchanged); `x1_hat = x_t + (1-t) v`; `L = L_cfm(UNcentred) + 20 t^2 L_bond + 5 t^2 L_rep`; `p_uncond = 0.1` |
| inference | `refine_sequential.py` | Stage 1: metal SBUs with n>=2; write back; Stage 2: linkers with halos rebuilt from the updated cell; `--n-passes 2`; `--noise-scale 0` (default); n==1 metals / guests untouched; lattice inherited; no clash relief |
| data | `build_halo_cache.py` | halo caches from the same ARC CSV as the Ab31 caches (`data/arc_co2_wc_mean_fd/*.csv`); y_mean/y_std copied from the Ab31 co2_wc chunk cache |
| eval | `uma_compare_stages.py`, `pragya/run_ab32_seq_phys.sh` | pre vs ab31 vs ab32 on the same 20 UMA MOFs (pre/ab31 rows reused from `<bridge>/uma_relax/results.jsonl`) |

Known limits (by design of the spec): atom types are not predicted (fixed); training halos are the clean ARC neighbours whereas at
inference they are PORMake atoms (stage coupling mitigates this, it does not remove it); x0 now includes a rigid chunk shift and `L_cfm` is uncentred, so the chunk can translate against its fixed halo to fix junction bonds.
Known limitation (local overfit test only): clean chunks acquire ~0.05 A residual internal pair RMS after refinement; re-measure after the real training.

Local smoke: `python tests/smoke_ab32.py` (needs torch + ase + pandas).
