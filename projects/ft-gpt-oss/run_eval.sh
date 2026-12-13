#!/usr/bin/env bash
# ft-gpt-oss rerun: paired base vs adapter, seeds 617-619, N=240/seed.
# Clean Halo image, 1x H100, public models only, no tokens.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=projects/ft-gpt-oss
ADAPTER="${ADAPTER:-IAmGodIAm/ft-gpt-oss-failure-mode-lora}"
mkdir -p "$P/runs-rerun" "$P/scores-rerun"
python "$P/eval_gptoss.py" --arm base --data "$P/data/eval.jsonl" --outdir "$P/runs-rerun"
python "$P/eval_gptoss.py" --arm tuned --adapter "$ADAPTER" --data "$P/data/eval.jsonl" --outdir "$P/runs-rerun"
python "$P/score_alt2.py" --gold "$P/data/eval.jsonl" \
  --pred "$P/runs-rerun/base-seed-617/preds.jsonl" \
  --pred "$P/runs-rerun/base-seed-618/preds.jsonl" \
  --pred "$P/runs-rerun/base-seed-619/preds.jsonl" --out "$P/scores-rerun/base.json"
python "$P/score_alt2.py" --gold "$P/data/eval.jsonl" \
  --pred "$P/runs-rerun/tuned-seed-617/preds.jsonl" \
  --pred "$P/runs-rerun/tuned-seed-618/preds.jsonl" \
  --pred "$P/runs-rerun/tuned-seed-619/preds.jsonl" --out "$P/scores-rerun/tuned.json"
