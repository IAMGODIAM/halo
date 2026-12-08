#!/usr/bin/env bash
# One epoch of the Nemotron Chancellor judge LoRA.
#
# Port of the ft-meta Chancellor fit/run_epoch.sh (Sarah, IAMGODIAM/halo
# projects/chancellor/fit/run_epoch.sh). Same shape: start fresh, stage
# the base, run the trainer on the H100-fit recipe, verify the adapter
# is loadable before it is used.
set -euo pipefail
cd "$(dirname "$0")/../.."

python -m venv .venv >/dev/null 2>&1 || true
. .venv/bin/activate
# The trainer uses AutoModelForCausalLM / AutoTokenizer. If your venv
# already has these packages at a compatible version, it will proceed
# without a download. The full environment is recorded in the epoch receipt.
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

# Stage the base if it is not already staged (never staged by the trainer).
[ -d checkpoints/chancellor-judge-nemotron-base ] || exit 1

PYTHONPATH=projects/chancellor-nemotron/fit:projects/chancellor-nemotron \
  python projects/chancellor-nemotron/fit/train_epoch.py \
  --config projects/chancellor-nemotron/fit/nemotron-sft-h100fit.yaml --root .

# Verify the adapter is loadable before it is used.
python - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
model = AutoModelForCausalLM.from_pretrained(
    "checkpoints/chancellor-judge-nemotron-base", dtype=torch.bfloat16,
    trust_remote_code=False, local_files_only=True)
model = PeftModel.from_pretrained(
    model, "checkpoints/chancellor-nemotron-h100fit",
    local_files_only=True)
print("Adapter load OK")
PY
