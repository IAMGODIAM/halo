#!/usr/bin/env bash
# One epoch of the Chancellor Judge on the COMPRESSED prompts (opt-nemotron).
#
# Adapted from the ft-nemotron port's fit/run_epoch.sh. Same shape:
# start fresh, stage the base, run the trainer on the H100-fit lean
# recipe, verify the adapter is loadable before it is used.
#
# GPU-ONLY: this script refuses to run without a GPU. The trainer
# (fit/train_epoch.py) is the port's trainer pointed at the lean
# recipe — it is NOT re-implemented here; the opt entry's CPU-side
# contribution is the data + the recipe, and the trainer is shared.
# Do not run this on a CPU box; the fit preflight (fit_test.py) is
# the CPU step.
set -euo pipefail
cd "$(dirname "$0")/../.."

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "No GPU on this box — the epoch cannot run here. Run fit/run_fit_test.sh first." >&2
  exit 2
fi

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

# NOTE: fit/train_epoch.py is the ft-nemotron port's trainer, shared
# with this entry. Point it at the lean recipe; it reads the dataset,
# LoRA targets, and max_length from the recipe, it does not guess them.
PYTHONPATH=projects/chancellor-nemotron/fit:projects/chancellor-nemotron-opt \
  python projects/chancellor-nemotron/fit/train_epoch.py \
  --config projects/chancellor-nemotron-opt/fit/nemotron-sft-opt-h100fit.yaml --root .

# Verify the adapter is loadable before it is used.
python - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
model = AutoModelForCausalLM.from_pretrained(
    "checkpoints/chancellor-judge-nemotron-base", dtype=torch.bfloat16,
    trust_remote_code=False, local_files_only=True)
model = PeftModel.from_pretrained(
    model, "checkpoints/chancellor-judge-nemotron-opt-h100fit",
    local_files_only=True)
print("Adapter load OK")
PY
