# Q3 audit — commands (all read-only on the workspace)

PY=/home/user/anaconda3/envs/pytorch_env/bin/python
cd /tmp/audit_q3
$PY inspect_ckpts.py   | tee inspect_ckpts.out    # metadata + param groups of release ard.pt / lrf.pt
$PY audit_overlaps.py  | tee audit_overlaps.out   # split / pairs / test / ARC-zip intersections + tokenizer fingerprint
$PY count_labels.py    | tee count_labels.out     # how many ARC-MOF structures carry a CO2-WC label
sha256sum <release_repo>/hiflow-mof/checkpoints/{lrf,ard}.pt   # matches SHA256SUMS.flagship
