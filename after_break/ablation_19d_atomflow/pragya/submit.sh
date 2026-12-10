#!/usr/bin/env bash
# Submit Ablation 19d jobs from pipeline root.
# Recommended E2E command (Crystal-Graph Differentiation + UMA Energy-Gradient
# Targeting → Stage-3 Atom Flow → GenEval + Comparison Table):
#   bash after_break/ablation_19d_atomflow/pragya/submit.sh graph_e2e
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_19d_atomflow/logs
sed -i 's/\r$//' after_break/ablation_19d_atomflow/pragya/*.sh \
  after_break/ablation_19d_atomflow/pragya/*.pbs 2>/dev/null || true

submit_one() {
    qsub "$1"
}

MODE="${1:-graph_e2e}"
case "$MODE" in
    graph_index)
        submit_one after_break/ablation_19d_atomflow/pragya/graph_index.pbs
        ;;
    graph_flow)
        submit_one after_break/ablation_19d_atomflow/pragya/graph_target_flow.pbs
        ;;
    graph_e2e)
        # Single GPU job (index + val-gated ascent + UMA graph targeting + Stage-3 flow + UMA top-1)
        # chained via afterok into 12h CPU GenEval + full comparison table.
        GTF_ID="$(qsub after_break/ablation_19d_atomflow/pragya/graph_target_flow.pbs)"
        echo "submitted graph_target_flow: $GTF_ID"
        GE_ID="$(qsub -W "depend=afterok:${GTF_ID}" \
          -v "ABL19D_GENEVAL_WHICH=graph_all" \
          -o "after_break/ablation_19d_atomflow/logs/geneval_graph_all.log" \
          after_break/ablation_19d_atomflow/pragya/geneval.pbs)"
        echo "submitted geneval_graph_all (afterok): $GE_ID"
        ;;
    graph_sweep)
        # Blend-weight sweep (+ UMA polish) reusing the finished run's targeted graphs.
        submit_one after_break/ablation_19d_atomflow/pragya/graph_sweep.pbs
        ;;
    ab7_baseline)
        # Unrelaxed UMA single-point error of Ablation-7 generations on the same queries.
        submit_one after_break/ablation_19d_atomflow/pragya/ab7_uma_baseline.pbs
        ;;
    diag)
        SW_ID="$(qsub after_break/ablation_19d_atomflow/pragya/graph_sweep.pbs)"
        echo "submitted graph_sweep: $SW_ID"
        AB_ID="$(qsub after_break/ablation_19d_atomflow/pragya/ab7_uma_baseline.pbs)"
        echo "submitted ab7_uma_baseline: $AB_ID"
        ;;
    clone)
        submit_one after_break/ablation_19d_atomflow/pragya/clone_atommof.pbs
        ;;
    prep)
        submit_one after_break/ablation_19d_atomflow/pragya/prep_mofid.pbs
        ;;
    index)
        submit_one after_break/ablation_19d_atomflow/pragya/rebuild_index.pbs
        ;;
    bridge)
        submit_one after_break/ablation_19d_atomflow/pragya/bridge_sample.pbs
        ;;
    flow)
        submit_one after_break/ablation_19d_atomflow/pragya/bb_flow.pbs
        ;;
    geneval)
        WHICH="${2:-graph_all}"
        qsub -v "ABL19D_GENEVAL_WHICH=$WHICH" \
          -o "after_break/ablation_19d_atomflow/logs/geneval_${WHICH}.log" \
          after_break/ablation_19d_atomflow/pragya/geneval.pbs
        ;;
    flow_then_geneval)
        FLOW_ID="$(qsub after_break/ablation_19d_atomflow/pragya/bb_flow.pbs)"
        echo "submitted flow: $FLOW_ID"
        GE_ID="$(qsub -W "depend=afterok:${FLOW_ID}" \
          -v "ABL19D_GENEVAL_WHICH=flow" \
          -o "after_break/ablation_19d_atomflow/logs/geneval_flow.log" \
          after_break/ablation_19d_atomflow/pragya/geneval.pbs)"
        echo "submitted geneval (afterok): $GE_ID"
        ;;
    all_runnable)
        IX_ID="$(qsub after_break/ablation_19d_atomflow/pragya/rebuild_index.pbs)"
        echo "submitted index: $IX_ID"
        FLOW_ID="$(qsub -W "depend=afterok:${IX_ID}" \
          after_break/ablation_19d_atomflow/pragya/bb_flow.pbs)"
        echo "submitted flow (afterok index): $FLOW_ID"
        GE_ID="$(qsub -W "depend=afterok:${FLOW_ID}" \
          -v "ABL19D_GENEVAL_WHICH=flow" \
          -o "after_break/ablation_19d_atomflow/logs/geneval_flow.log" \
          after_break/ablation_19d_atomflow/pragya/geneval.pbs)"
        echo "submitted geneval (afterok flow): $GE_ID"
        ;;
    *)
        echo "usage: $0 [graph_e2e|graph_index|graph_flow|graph_sweep|ab7_baseline|diag|geneval [graph_all|graph_flow|graph_top1|pre_flow|flow|bridge]|flow|bridge|index|prep|clone]" >&2
        exit 1
        ;;
esac
qstat -u "$USER" 2>/dev/null | head -25 || true
