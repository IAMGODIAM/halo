#!/usr/bin/env bash
# Candidate #13 — TRAINING RUN, attempt 2 (box 2, GPU 6 ONLY).
# Runs train_trl.py (SFTTrainer API) in the Halo blackwell-1.3.0 container.
# Attempt 1 failed at dataset load: `trl sft` CLI cannot take a local
# .jsonl path in TRL 1.14.2. Hyperparameters identical to the frozen recipe.
set -euo pipefail
cd /home/ubuntu/recon13-structured-output
IMG=public.ecr.aws/whitecircle/halo:blackwell-1.3.0
echo "train start $(date -u +%H:%M:%S)"
docker run --rm --gpus device=6 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  -v /home/ubuntu/recon13-structured-output:/home/ubuntu/recon13-structured-output \
  -w /home/ubuntu/recon13-structured-output "$IMG" \
  python3 train_trl.py
echo "train end $(date -u +%H:%M:%S)"
sha256sum runs/adapter_seed617/adapter_model.safetensors > runs/adapter_seed617/adapter.sha256
cat runs/adapter_seed617/adapter.sha256
ls -la runs/adapter_seed617/
