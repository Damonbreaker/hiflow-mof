#!/usr/bin/env bash
# Submit the after_break sequential ODAC jobs. Run from anywhere; it cd's to
# the pipeline root so PBS log paths (after_break/logs/) resolve.
#
#   bash after_break/pragya/submit_odac_nle150_seq.sh A    # Part A only (default)
#   bash after_break/pragya/submit_odac_nle150_seq.sh B    # Part B only (needs finished A)
#   bash after_break/pragya/submit_odac_nle150_seq.sh AB   # A, then B if A exits cleanly
#   PARTB_UMA=frozen bash ... B                             # frozen-UMA decoder instead of fine-tuned
#
# Resume after a walltime kill: rerun with the same letter; training picks up
# last.ckpt in the run dir.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/logs

MODE="${1:-A}"

# Jobs of the same part share one run dir (checkpoints, last.ckpt, log), so
# never queue a second copy while one is queued or running. FORCE=1 overrides.
active_jobs() {
    qstat -u "$USER" 2>/dev/null | awk -v name="$1" '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}'
}
refuse_if_active() {
    local ids
    ids=$(active_jobs "$1")
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$1 already queued/running: $(echo $ids)" >&2
        echo "Not submitting a duplicate (would clobber the shared run dir). Use FORCE=1 to override." >&2
        exit 1
    fi
}
case "$MODE" in
    A) refuse_if_active odac_seqA ;;
    B) refuse_if_active odac_seqB ;;
    AB) refuse_if_active odac_seqA; refuse_if_active odac_seqB ;;
esac

case "$MODE" in
    A)
        qsub after_break/pragya/train_odac_nle150_seq_partA.pbs
        ;;
    B)
        qsub -v PARTB_UMA="${PARTB_UMA:-finetune}" after_break/pragya/train_odac_nle150_seq_partB.pbs
        ;;
    AB)
        JOB_A=$(qsub after_break/pragya/train_odac_nle150_seq_partA.pbs)
        echo "Part A job: $JOB_A"
        JOB_B=$(qsub -W depend=afterok:"$JOB_A" -v PARTB_UMA="${PARTB_UMA:-finetune}" \
            after_break/pragya/train_odac_nle150_seq_partB.pbs)
        echo "Part B job: $JOB_B (starts after A succeeds)"
        ;;
    *)
        echo "usage: $0 [A|B|AB]" >&2
        exit 1
        ;;
esac

qstat -u "$USER" 2>/dev/null | grep -iE 'odac_seq' || qstat -u "$USER" 2>/dev/null | head -20
