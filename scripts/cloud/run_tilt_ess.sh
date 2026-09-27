#!/usr/bin/env bash
# Milder-tilt follow-up to the IW ablation: g3_corpus_tilt_lora at ESS/B 0.8 then 0.9,
# 3 seeds each, same lr / test pool / corpus guard as the ESS-0.5 run. Resumable: rerun
# the same command after a preemption. Launch detached from the repo root (/home/tabzz):
#   setsid nohup bash scripts/cloud/run_tilt_ess.sh > /home/sweep_tilt_ess.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUNS="${RUNS:-runs}"
FRACS="${FRACS:-08 09}"
for f in $FRACS; do
  root="$RUNS/corpus_tilt_ess$f"
  mkdir -p "$root"
  # Reuse the G1 reference of the ESS-0.5 run (same test pool) instead of re-scoring it.
  if [ -d "$RUNS/corpus_tilt" ]; then
    cp -n "$RUNS"/corpus_tilt/g1* "$root"/ 2>/dev/null || true
  fi
  python -m experiments.paper1.g2_sweep --config "g3_corpus_tilt_lora_ess$f" \
    --lrs 1e-4 --gammas 0 --seeds 0,1,2 --root "$root" \
    --ckpt-every 200 --train-corpus experiments/corpus/train_corpus.csv
done
