#!/bin/bash
# Submit three independent one-GPU runs for one shared dataset.
#
# Usage:
#   bash pragya/submit_comparison_suite.sh perov_5
#   bash pragya/submit_comparison_suite.sh mp_20

set -uo pipefail

submit_one() {
    local script="$1"
    echo "Submitting $script ..."
    if job_id=$(qsub "$script"); then
        echo "$job_id"
        return 0
    fi
    echo "FAILED: $script" >&2
    return 1
}

case "${1:?dataset must be perov_5 or mp_20}" in
  perov_5)
    scripts=(
      pragya/train_joint_perov_100ep.pbs
      pragya/train_cdvae_perov_100ep.pbs
      pragya/train_crystalflow_perov_100ep.pbs
    )
    ;;
  mp_20)
    scripts=(
      pragya/train_joint_mp20_100ep.pbs
      pragya/train_cdvae_mp20_100ep.pbs
      pragya/train_crystalflow_mp20_100ep.pbs
    )
    ;;
  *)
    echo "dataset must be perov_5 or mp_20" >&2
    exit 2
    ;;
esac

failed=0
for script in "${scripts[@]}"; do
    if ! submit_one "$script"; then
        failed=1
    fi
done

if [ "$failed" -ne 0 ]; then
    echo >&2
    echo "One or more submissions failed. Common causes on PRAGYA standard queue:" >&2
    echo "  - walltime above queue max (scripts use 48:00:00)" >&2
    echo "  - concurrent GPU cap (wait for running jobs, then resubmit failed scripts)" >&2
    echo "  - check limits: qstat -Qf standard | grep -i wall" >&2
    exit 1
fi
