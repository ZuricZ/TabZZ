#!/usr/bin/env bash
# One-shot environment for a rented Linux GPU box (Ubuntu + NVIDIA driver, CUDA >= 12.8).
#
#   cd "$HOME"   # on paused/spot boxes often only $HOME persists (e.g. /home); / and /root are wiped
#   git clone <repo> tabzz && cd tabzz && git checkout fix/d1-audit
#   bash scripts/cloud/setup.sh            # ~3-5 min: uv, Python 3.13 venv, deps, prefetch, checks
#   source .venv/bin/activate
#   python -m experiments.paper1.g2_sweep --timing g2_uniform_full,stage0_smoke
#
# Idempotent: rerun after a spot preemption on a fresh disk. Set TORCH_INDEX to change CUDA build
# and SKIP_PREFETCH=1 / SKIP_TESTS=1 to skip those stages.
set -euo pipefail
cd "$(dirname "$0")/../.."

TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.10.0}"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.13 --allow-existing .venv
# shellcheck disable=SC1091
source .venv/bin/activate

uv pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX"
uv pip install -r scripts/cloud/requirements.txt
# No deps re-resolution: everything is pinned above; editable installs of the vendored
# TabICL (pristine subtree) and this repo.
uv pip install --no-deps -e third_party/tabicl -e .

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA not visible to torch"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} | {p.name} | {p.total_memory / 2**30:.0f} GiB | bf16={torch.cuda.is_bf16_supported()}")
PY

if [[ "${SKIP_PREFETCH:-0}" != "1" ]]; then
  python scripts/cloud/prefetch.py
fi
if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
  # CPU-only fast suite: proves the install, touches no GPU.
  CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q -p no:cacheprovider
fi
echo "setup OK — next: source .venv/bin/activate && python -m experiments.paper1.g2_sweep --timing g2_uniform_full,stage0_smoke"
