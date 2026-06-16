#!/usr/bin/env bash
# smoke_all.sh — Run all tiny experiment configs in sequence.
# Exits immediately on the first failure (set -e).
#
# Usage:
#   bash experiments/paper1/smoke_all.sh
#   # or, if marked executable:
#   ./experiments/paper1/smoke_all.sh
set -euo pipefail

CONDA_ENV=tabzz
RUN="conda run -n $CONDA_ENV python"

echo "=== L0: test suite ==="
conda run -n $CONDA_ENV python -m pytest tests/ -q --tb=short

echo ""
echo "=== L1: mechanism diagnostics ==="
$RUN experiments/local/l1_checks.py

echo ""
echo "=== Smoke: all tiny experiment configs ==="

for cfg in \
    headline_tiny \
    uniform_control_tiny \
    stage0_smoke_tiny \
    headline_nll_tiny \
    headline_progress_tiny \
    headline_saddle_tiny \
    headline_anchor_tiny \
    oracle_crps_tiny \
    lora_r4_tiny \
    lora_r64_tiny \
    saddle_nll_tiny \
    learnable_crps_tiny
do
    echo "--- $cfg ---"
    $RUN experiments/paper1/run_experiment.py "$cfg" --device cpu
done

echo ""
echo "=== All smoke checks passed — ready for L2 gate ==="
echo "    Run: conda run -n $CONDA_ENV python experiments/local/l2_gate.py"
