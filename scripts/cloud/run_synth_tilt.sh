#!/usr/bin/env bash
# Synthetic oracle-tilt runs (docs/design/2026-09-27-synthetic-oracle-tilt-design.md, §5).
# Run from the repo root (/home/tabzz), detached:
#   setsid nohup bash scripts/cloud/run_synth_tilt.sh probe      > /home/synth_probe.log 2>&1 &
#   setsid nohup bash scripts/cloud/run_synth_tilt.sh lr         > /home/synth_lr.log 2>&1 &
#   setsid nohup bash scripts/cloud/run_synth_tilt.sh main 1e-6  > /home/synth_main.log 2>&1 &
# Short budget run (2026-09-28): skip probe and lr, run `main 1e-6` only. Seeds run paired
# (uniform then tilt per seed), so a stopped run still leaves matched seeds to compare.
# Every stage is resumable: rerun the same command after a pause.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_ALLOC_CONF=expandable_segments:True
stage="${1:?stage: probe | lr | main <lr>}"
reuse_g1() { mkdir -p "$1"; cp -n runs/corpus_tilt/g1.pt runs/corpus_tilt/g1.csv "$1"/ 2>/dev/null || true; }
sweep() { python -m experiments.paper1.g2_sweep --gammas 0.003 --ckpt-every 200 \
  --train-corpus experiments/corpus/train_corpus.csv "$@"; }
case "$stage" in
  probe)
    # The timing run below and all later stages use max_seq_len=512 from the s_synth_* presets.
    # Choosing 1024 rows from this probe means changing max_seq_len in those presets
    # (experiments/paper1/configs.py) before the lr stage.
    python -m experiments.paper1.oracle_probe --lens 512,1024 --oracle 16 --batches 4
    reuse_g1 runs/synth_timing
    python -m experiments.paper1.g2_sweep --root runs/synth_timing \
      --timing s_synth_uniform_full,s_synth_oracle_tilt_full ;;
  lr)
    reuse_g1 runs/synth_uniform_lr
    sweep --config s_synth_uniform_full --lrs 1e-6,3e-6 --seeds 0 --root runs/synth_uniform_lr ;;
  main)
    lr="${2:?main needs the lr chosen on val}"
    for seed in 0 1 2; do
      for arm in uniform oracle_tilt; do
        reuse_g1 "runs/synth_$arm"
        sweep --config "s_synth_${arm}_full" --lrs "$lr" --seeds "$seed" --root "runs/synth_$arm"
      done
    done
    for arm in uniform oracle_tilt; do  # every cell exists by now: this only prints the 3-seed summary
      sweep --config "s_synth_${arm}_full" --lrs "$lr" --seeds 0,1,2 --root "runs/synth_$arm"
    done ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
