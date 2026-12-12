#!/usr/bin/env bash
# EDEN Stage 5 round 3 — reproduce the frozen paired eval (run.command).
#
# What it does, in order:
#   1. Fetches the base model (nvidia/Nemotron-3.5-Lightning-30B-A3B-BF16,
#      revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9) and the round-3
#      LoRA adapter (IAmGodIAm/eden-stage5-nemotron-lightning-lora-r3) from
#      Hugging Face into $WORK (default ./work).
#   2. Merges the adapter onto the base with merge_manual_r3.py (the filed
#      script, byte-identical to the as-run merge; paths overridden in-process
#      because the filed script carries the as-run box paths as defaults).
#      The merge is REQUIRED: vLLM 0.32.0 cannot load this adapter
#      (LORA_WITH_EP_EXPERT_LORA expert projections are an unsupported LoRA
#      weight), and stock PEFT 0.22.0 cannot load it either. The tuned model
#      is therefore served as a merged full model, exactly as measured.
#   3. Serves the base on GPU 0:8124 as nemotron-3.5-lightning and the merged
#      tuned model on GPU 1:8128 as tuned-nemotron-v1 (vLLM 0.32.0 image,
#      same flags as the measured run), then runs the frozen paired eval
#      (seeds 617/618/619, --determinism) against both servers.
#   4. Prints the per-seed summary lines. Expected (measured 2026-12-08):
#      seed 617: base 0.0 / tuned 0.775; seed 618: base 0.0 / tuned 0.8125;
#      seed 619: base 0.0 / tuned 0.7625; mean paired delta +0.7833.
#
# Needs: 2 GPUs on one node (measured on 1x B200 per server; TP=1 each),
# docker with the public Halo vLLM image, python3 with torch/transformers/
# safetensors + huggingface_hub, and network access to Hugging Face.
# The base download is ~62 GB and the adapter ~1.7 GB; that time is
# network-bound and is NOT inside the minutes quoted in submission.yaml.
# The merge + serve + eval portion is ~10-12 minutes on a B200 node.
# Servers are stopped on exit (trap). Nothing is written outside $WORK
# except the eval outputs under runs/ in this directory.
# STAGED REPAIR (2026-12-12, halo-redteam): portable cwd (cd "$ROOT"; the
# filed script assumed cwd=projects/eden-stage5 while the declared command
# runs from repo root, so the merge import and scripts/configs/runs paths
# all broke), adapter pinned to its measured revision, BASE_GPU/TUNED_GPU
# overridable, stale-container pre-clean, gated-base failure message,
# RUNS_DIR artifact staging, summary read via argv, --check mode.
# 2026-12-12 clean-image acceptance: host-python dep bootstrap (above).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$ROOT/work}"
BASE_REPO="nvidia/Nemotron-3.5-Lightning-30B-A3B-BF16"
BASE_REVISION="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
ADAPTER_REPO="IAmGodIAm/eden-stage5-nemotron-lightning-lora-r3"
ADAPTER_REVISION="${ADAPTER_REVISION:-b2a79605accb4ef8b1ec32a40a785fb9813aaef8}"
BASE_GPU="${BASE_GPU:-0}"
TUNED_GPU="${TUNED_GPU:-1}"
RUNS_DIR="${RUNS_DIR:-$ROOT/runs}"
cd "$ROOT"
if [ "${1:-}" = "--check" ]; then
  echo "run_eval.sh --check: root=$ROOT work=$WORK runs=$RUNS_DIR base_gpu=$BASE_GPU tuned_gpu=$TUNED_GPU"
  echo "  base=$BASE_REPO@$BASE_REVISION adapter=$ADAPTER_REPO@$ADAPTER_REVISION"
  for f in merge_manual_r3.py scripts/paired_eval.py configs/task-teaching-heldout-v1.yaml configs/splits-v1.yaml; do
    [ -f "$ROOT/$f" ] || { echo "run_eval.sh --check: MISSING $ROOT/$f" >&2; exit 1; }
  done
  echo "run_eval.sh --check: all local inputs present (no download, no docker, no GPU touched)"
  exit 0
fi
# Clean-image bootstrap (2026-12-12 acceptance defect: stock Lambda image
# host python3 has torch but no huggingface_hub, so the fetch died instantly).
# Install only missing pure deps into $WORK/pylibs (never system-wide);
# a host that already provides them is untouched.
mkdir -p "$WORK"
if ! python3 -c "import huggingface_hub, transformers, safetensors, yaml, requests" >/dev/null 2>&1; then
  echo "== bootstrap missing python deps into $WORK/pylibs =="
  python3 -m pip --version >/dev/null 2>&1 || python3 -m ensurepip --upgrade
  python3 -m pip install --quiet --target "$WORK/pylibs" \
    huggingface_hub transformers safetensors pyyaml requests
  export PYTHONPATH="$WORK/pylibs${PYTHONPATH:+:$PYTHONPATH}"
fi
python3 -c "import huggingface_hub, transformers, safetensors; print('deps huggingface_hub', huggingface_hub.__version__, 'transformers', transformers.__version__, 'safetensors', safetensors.__version__)"
BASE_DIR="$WORK/base"
ADAPTER_DIR="$WORK/adapter"
MERGED_DIR="$WORK/tuned-r3"

mkdir -p "$WORK"
echo "== fetch base ($BASE_REPO @ $BASE_REVISION) =="
python3 - "$BASE_REPO" "$BASE_REVISION" "$BASE_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    snapshot_download(repo_id=repo, revision=rev, local_dir=out)
except Exception as e:
    raise SystemExit(f"base fetch failed ({e}). The base repo is gated on Hugging Face: "
                     "accept the licence for the pinned revision and provide HF_TOKEN, "
                     "or pre-stage the base at " + out) from e
print("base downloaded to", out)
EOF

echo "== fetch adapter ($ADAPTER_REPO) =="
python3 - "$ADAPTER_REPO" "$ADAPTER_REVISION" "$ADAPTER_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(repo_id=repo, revision=rev, local_dir=out)
print("adapter downloaded to", out)
EOF

echo "== merge adapter onto base (merge_manual_r3.py, paths overridden) =="
CUDA_VISIBLE_DEVICES="$BASE_GPU" USE_HUB_KERNELS=0 python3 - "$ROOT" "$BASE_DIR" "$ADAPTER_DIR" "$MERGED_DIR" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import merge_manual_r3 as m
m.BASE, m.ADAPTER, m.OUT = sys.argv[2], sys.argv[3], sys.argv[4]
raise SystemExit(m.main())
EOF

cleanup() {
  docker rm -f eden-stage5-eval-base-rerun eden-stage5-eval-tuned-r3-rerun >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup  # pre-clean stale containers from an interrupted rerun

echo "== serve base on GPU 0:8124 =="
docker run -d --name eden-stage5-eval-base-rerun --gpus "device=$BASE_GPU" --shm-size 16g \
  -p 8124:8124 -v "$BASE_DIR:/model:ro" public.ecr.aws/whitecircle/halo:vllm-0.32.0 \
  /model --served-model-name nemotron-3.5-lightning --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto --enable-prefix-caching \
  --max-model-len 4096 --port 8124

echo "== serve tuned (merged) on GPU 1:8128 =="
docker run -d --name eden-stage5-eval-tuned-r3-rerun --gpus "device=$TUNED_GPU" --shm-size 16g \
  -p 8128:8128 -v "$MERGED_DIR:/model:ro" public.ecr.aws/whitecircle/halo:vllm-0.32.0 \
  /model --served-model-name tuned-nemotron-v1 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto --enable-prefix-caching \
  --max-model-len 4096 --port 8128

echo "== wait for both servers =="
for port in 8124 8128; do
  for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then break; fi
    sleep 5
  done
  curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null || { echo "server on $port never came up"; exit 1; }
done
echo "both servers up"

echo "== frozen paired eval, seeds 617/618/619 =="
export EDEN_VLLM_URL=http://127.0.0.1:8124/v1
export EDEN_VLLM_URL_TUNED=http://127.0.0.1:8128/v1
export USE_HUB_KERNELS=0
for seed in 617 618 619; do
  python3 "$ROOT/scripts/paired_eval.py" --policies base-nemotron-v1,tuned-nemotron-v1 \
    --config "$ROOT/configs/task-teaching-heldout-v1.yaml" --splits "$ROOT/configs/splits-v1.yaml" \
    --seed-set heldout --sampling-seed "$seed" --out "$RUNS_DIR/r3-seed-$seed" --determinism
  [ -f "$RUNS_DIR/r3-seed-$seed/summary.json" ] || { echo "seed $seed: summary.json missing under $RUNS_DIR" >&2; exit 1; }
  python3 - "$RUNS_DIR/r3-seed-$seed/summary.json" "$seed" <<'EOF'
import json, sys
print("seed", sys.argv[2] + ":", json.load(open(sys.argv[1])))
EOF
done
echo "== done =="
