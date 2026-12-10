# H₂O RetFlow “beats neighbour” run (submitted 2026-11-23)

## Objective
Unseen-parent `frac_flow_beats_retrieval_sur` (and `_label`) **> 0.5** with:
- condition = `h2o_up_mean` (log1p), `ABL20_FD=1`
- retrieval start = DFT-energy nearest (other parent, N tol)
- score via Ablation-20 critic

## PBS chain (`all_beats`)
| Job ID | Name | Role |
|---|---|---|
| **197318** | `ab20_prep` | property CSVs + `retrieval_energy` |
| **197319** | `ab20_s2` | Stage-2 prior (held on prep) |
| **197320** | `ab20_s3` | Stage-3 flow (held on s2) |
| **197321** | `ab20_crit_escn` | uptake critic (held on prep) |
| **197322** | `ab20_estart` | DFT cloud + energy-start gen/score (held on s3+critic) |

DFT train cache: `data/odac_nle150/train.pt`

## Check on PRAGYA
```bash
source /etc/profile.d/pbs.sh
qstat -u $USER | grep ab20
# when estart finishes:
cat after_break/ablation_20_property_flow/BEATS_NEIGHBOUR_h2o_up_mean_fd.json
```

## If objective_met=false
Stop encoder/JEPA scaling; move to BB/topology-level generation (plan §4).
If true, repeat with `ABL20_PROP=co2_up_mean`.

## Ab24
Closed negative: energy-conditioned JEPA (PaiNN/GemNet) does not beat energy prior — see `ablation_24/JOB_STATUS_ab24.md`.
