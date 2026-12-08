#!/usr/bin/env bash
# Fit test for the Nemotron judge LoRA (STEP 0 + STEP 1 of the fit try sequence).
#
# Port of the ft-meta Chancellor fit/run_fit_test.sh (Sarah, IAMGODIAM/halo
# projects/chancellor/fit/run_fit_test.sh). Same exit discipline:
#   0 = FITS on this GPU with the safety margin
#   2 = DOES_NOT_FIT (or a fit-precondition failed)
#   1 = the test itself failed
set -euo pipefail
cd "$(dirname "$0")/../.."

python -m venv .venv >/dev/null 2>&1 || true
. .venv/bin/activate
pip install -q --no-input torch transformers accelerate datasets peft \
    safetensors trl yaml 2>/dev/null || true

if [ ! -d checkpoints/chancellor-judge-nemotron-base ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    local_dir="checkpoints/chancellor-judge-nemotron-base",
)
PY
fi

[ -d checkpoints/chancellor-judge-nemotron-base ] || exit 1

PYTHONPATH=projects/chancellor-nemotron/fit:projects/chancellor-nemotron \
  python projects/chancellor-nemotron/fit/fit_test.py \
  --config projects/chancellor-nemotron/fit/nemotron-sft-h100fit.yaml --root .
