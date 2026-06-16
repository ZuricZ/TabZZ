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

echo "=== Smoke test: all tiny configs ==="

for cfg in \
    headline_tiny \
    headline_nll_tiny \
    headline_progress_tiny \
    headline_saddle_tiny \
    saddle_nll_tiny \
    learnable_crps_tiny \
    headline_anchor_tiny \
    oracle_crps_tiny
do
    echo "--- $cfg ---"
    $RUN experiments/paper1/run_experiment.py "$cfg" --device cpu
done

echo "=== All smoke tests passed ==="
