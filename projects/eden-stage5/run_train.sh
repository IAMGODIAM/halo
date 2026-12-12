#!/usr/bin/env bash
# EDEN Stage 5 round 3 — training command (finetune.command).
#
# The training as run (2026-12-08, box halo-grpo-b200-01, GPU 7, 637.4 s,
# 180/180 steps, final train_loss -0.06343) was:
#   CUDA_VISIBLE_DEVICES=7 HF_HOME=<train-dir>/hf-home HF_HUB_OFFLINE=1 \
#     USE_HUB_KERNELS=0 PYTHONPATH=<halo-checkout> \
#     <venv>/bin/torchrun --nproc_per_node=1 --master_port=29511 \
#     scripts/training/grpo/offline.py \
#     <train-dir>/full-offline-grpo-lightning-ep1-lora-round3.yaml
#
# This wrapper reproduces that launch from a fresh checkout. It fetches the
# base model and the training dataset from Hugging Face, verifies the
# dataset SHA256 (ea75742229506bc8f691be73264ebdcbeccfb1221c3f280396a87a3c8d6cee02),
# and writes a RUN copy of the filed recipe with the three local paths
# (model_name_or_path, dataset, output_dir) pointed at the fetched dirs.
# The FILED recipe (full-offline-grpo-lightning-ep1-lora-round3.yaml) is
# byte-identical to the as-run recipe (SHA256
# fd76e3204ce56a401f14e66c7e68906ac534a13e8487a3e076e3abb0a9060b23); only the
# run copy's paths differ. Every other line is the shipped Halo offline-GRPO
# recipe for Nemotron 3.5 Lightning, adapted: expert_parallel_size 8 -> 1,
# use_peft with LoRA r32/alpha64, max_steps 180, report_to none.
#
# Needs: a Halo checkout (scripts/training/grpo/offline.py), a venv with
# torch 2.11 + the Halo deps, 1 GPU (measured on 1x B200, peak 69,562 MiB),
# and network access to Hugging Face for the base (~62 GB) + dataset.
# Set HALO_ROOT, VENV_BIN, WORK, GPU as needed; defaults below mirror the
# as-run layout.
# STAGED REPAIR (2026-12-12): HALO_ROOT default is the repo root
# ($ROOT/../.., not ../../../..), GPU default 0 (not the as-run box's 7),
# VENV_BIN defaults beside python3, dataset staged under $WORK (not /tmp),
# recipe path replacements asserted (silent no-op was possible).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HALO_ROOT="${HALO_ROOT:-$(cd "$ROOT/../.." && pwd)}"
VENV_BIN="${VENV_BIN:-$(dirname "$(command -v python3)")}"
WORK="${WORK:-$ROOT/work-train}"
GPU="${GPU:-0}"
BASE_REPO="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
BASE_REVISION="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
DATASET_REPO="IAmGodIAm/eden-stage5-teaching-sft-r3"
DATASET_SHA="ea75742229506bc8f691be73264ebdcbeccfb1221c3f280396a87a3c8d6cee02"

mkdir -p "$WORK"
echo "== fetch base ($BASE_REPO @ $BASE_REVISION) =="
python3 - "$BASE_REPO" "$BASE_REVISION" "$WORK/base" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])
print("base downloaded")
EOF

echo "== fetch dataset ($DATASET_REPO) and verify SHA256 =="
python3 - "$DATASET_REPO" "$WORK/dataset-round3.jsonl" "$DATASET_SHA" <<'EOF'
import hashlib, sys
from huggingface_hub import hf_hub_download
repo, out, want = sys.argv[1], sys.argv[2], sys.argv[3]
import os
os.makedirs(os.path.join(os.path.dirname(out), ".hf-dataset"), exist_ok=True)
p = hf_hub_download(repo_id=repo, filename="dataset-round3.jsonl", repo_type="dataset",
                    local_dir=os.path.join(os.path.dirname(out), ".hf-dataset"))
import shutil
shutil.copyfile(p, out)
h = hashlib.sha256(open(out, "rb").read()).hexdigest()
assert h == want, f"dataset SHA mismatch: {h} != {want}"
print("dataset verified:", h)
EOF

echo "== write run copy of the recipe with local paths =="
python3 - "$ROOT/full-offline-grpo-lightning-ep1-lora-round3.yaml" "$WORK" <<'EOF'
import sys
src, work = sys.argv[1], sys.argv[2]
text = open(src).read()
for old, new in [("/home/ubuntu/stage5-weights/nemotron-3.5-lightning", work + "/base"),
                 ("/home/ubuntu/stage5-train/dataset-round3.jsonl", work + "/dataset-round3.jsonl"),
                 ("/home/ubuntu/stage5-train/checkpoints-round3", work + "/checkpoints-round3")]:
    assert old in text, f"recipe path not found (filed recipe changed?): {old}"
    text = text.replace(old, new)
open(work + "/recipe-run.yaml", "w").write(text)
print("run recipe written to", work + "/recipe-run.yaml")
EOF

echo "== train (180 steps, offline GRPO, LoRA r32/alpha64) =="
[ -f "$HALO_ROOT/scripts/training/grpo/offline.py" ] || { echo "run_train.sh: $HALO_ROOT/scripts/training/grpo/offline.py not found; set HALO_ROOT to the Halo checkout" >&2; exit 1; }
[ -x "$VENV_BIN/torchrun" ] || { echo "run_train.sh: $VENV_BIN/torchrun not executable; set VENV_BIN" >&2; exit 1; }
cd "$HALO_ROOT"
CUDA_VISIBLE_DEVICES="$GPU" HF_HOME="$WORK/hf-home" HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 \
  PYTHONPATH="$HALO_ROOT" "$VENV_BIN/torchrun" --nproc_per_node=1 --master_port=29511 \
  scripts/training/grpo/offline.py "$WORK/recipe-run.yaml"
echo "== done; adapter at $WORK/checkpoints-round3/checkpoint-180 =="
