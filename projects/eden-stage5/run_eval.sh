#!/usr/bin/env bash
# EDEN Stage 5 round 3 — reproduce the frozen paired eval (run.command).
#
# What it does, in order:
#   1. Fetches the base model (nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16,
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
#   4. Prints the per-seed summary lines. Headline = MEASURED clean-image
#      reproduction (2026-12-13, exact declared command, fresh clone,
#      2x H100 80GB, exit 0): mean paired delta +0.7667; per-seed paired
#      deltas seed 617 +0.75 (base 0.0125 / tuned 0.7625), seed 618 +0.775
#      (base 0.0 / tuned 0.775), seed 619 +0.775 (base 0.0 / tuned 0.775);
#      determinism 120/120, 0 mismatches. The original B200 measurement
#      +0.7833 (2026-12-08; tuned 0.775 / 0.8125 / 0.7625) is historical
#      and was NOT reproduced exactly (reproduced headline -0.0166 lower;
#      cause NOT MEASURED). Below-minimum N: N=20 episodes per seed is
#      below the Eval Scale Standard minimum fileable N=30 per seed
#      (standard 80, strong 300); read the numbers at that scale.
#
# Needs: 2 GPUs on one node with 80 GB+ each (original measurement on
# 1x B200 per server, TP=1 each; headline reproduction measured on
# 2x H100 80GB — manifest hardware B200 is the original measured/ranked
# type, headline value is the reproduced +0.7667),
# docker with the public Halo vLLM image (pinned by digest below), python3
# with torch, and network access to Hugging Face. Python deps are always
# installed pinned (transitives included) into $WORK/pylibs; host versions
# are never trusted.
# The base download is ~62 GB and the adapter ~1.7 GB; that time is
# network-bound and is NOT inside the minutes quoted in submission.yaml.
# The merge + serve + eval portion is ~10-12 minutes on a B200 node
# (headline reproduction ran the same command on 2x H100 80GB).
# The adapter is fetched FIRST as a fail-fast falsifier (hash-checked)
# before the 62 GB base fetch.
# Servers are stopped on exit (trap). Nothing is written outside $WORK
# except the eval outputs under runs/ in this directory.
# STAGED REPAIR (2026-12-12, halo-redteam): portable cwd (cd "$ROOT"; the
# filed script assumed cwd=projects/eden-stage5 while the declared command
# runs from repo root, so the merge import and scripts/configs/runs paths
# all broke), adapter pinned to its measured revision, BASE_GPU/TUNED_GPU
# overridable, stale-container pre-clean, base-fetch failure message,
# RUNS_DIR artifact staging, summary read via argv, --check mode.
# 2026-12-12 clean-image acceptance: host-python dep bootstrap (above).
# 2026-12-13 attempt7: --max-num-seqs 256 both servers (attempt6 vLLM crash:
# default max_num_seqs 1024 exceeds Mamba cache blocks 455 on H100 80GB).
# 2026-12-12 fix+rerun (Chamberlain exact): bootstrap pinned incl.
# transitives + always-install/version-replace (unpinned resolve crashed
# adapter fetch: huggingface_hub 2.7.0/httpx2 decoder on python3.10);
# adapter-first hash-checked falsifier; vLLM image pinned by digest;
# 2x80GB+ reproduction documented (B200 measured, H100 acceptance).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$ROOT/work}"
BASE_REPO="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
BASE_REVISION="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
ADAPTER_REPO="IAmGodIAm/eden-stage5-nemotron-lightning-lora-r3"
ADAPTER_REVISION="${ADAPTER_REVISION:-b2a79605accb4ef8b1ec32a40a785fb9813aaef8}"
BASE_GPU="${BASE_GPU:-0}"
TUNED_GPU="${TUNED_GPU:-1}"
# vLLM image pinned by digest (tag vllm-0.32.0 is mutable; digest recorded
# from the measured acceptance pull).
VLLM_IMAGE="public.ecr.aws/whitecircle/halo@sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41"
ADAPTER_SHA256="408d07522f7907828649be2f089f36e91983156cb6e0ac39e9513c04ef8343dc"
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
# Clean-image bootstrap (2026-12-12 acceptance defects: stock Lambda image
# host python3.10 has torch but no huggingface_hub; the unpinned bootstrap
# then resolved huggingface_hub 2.7.0/httpx2 whose decoder crashed the
# adapter fetch). ALWAYS install the exact pinned set — transitives
# included, --no-deps so nothing floats — into a fresh $WORK/pylibs and
# prepend it; host-provided versions are never trusted or left in path.
# Pins resolved/proven for python3.10 (huggingface_hub 1.33.0 is the last
# classic-httpx line satisfying transformers 5.20.2's hub>=1.31,<3).
PINNED_DEPS=(
  "accelerate==1.15.0"  # merge device_map (rerun attempt3 defect)
  "annotated-doc==0.0.6"
  "annotated-types==0.8.0"
  "anyio==4.16.0"
  "certifi==2026.11.20"
  "charset-normalizer==3.5.3"
  "click==8.5.1"
  "exceptiongroup==1.3.1"
  "filelock==4.1.0"
  "fsspec==2026.9.0"
  "h11==0.16.0"
  "hf-xet==1.8.2"
  "httpcore==1.0.9"
  "httpx==0.29.0"
  "huggingface_hub==1.33.0"
  "idna==3.22"
  "markdown-it-py==4.3.0"
  "mdurl==0.1.2"
  "numpy==1.26.4"  # <2: host torch/scipy compiled vs numpy1 (rerun defect 2026-12-12)
  "packaging==26.4"
  "Pillow==12.0.0"  # host PIL too old for transformers image_utils (attempt4 defect)
  "psutil==7.2.2"
  "pydantic==2.14.4"
  "pydantic-core==2.50.5"
  "Pygments==2.21.0"
  "pyyaml==6.0.3"
  "regex==2026.9.29"
  "requests==2.32.5"
  "rich==15.0.0"
  "safetensors==0.8.0"
  "shellingham==1.5.4"
  "tokenizers==0.23.3"
  "tomli==2.3.0"
  "tqdm==4.70.1"
  "transformers==5.20.2"
  "typer==0.29.1"
  "typing-extensions==4.16.0"
  "typing-inspection==0.4.5"
  "urllib3==2.8.0"
)
mkdir -p "$WORK"
echo "== bootstrap pinned python deps into $WORK/pylibs (always-install) =="
python3 -m pip --version >/dev/null 2>&1 || python3 -m ensurepip --upgrade
rm -rf "$WORK/pylibs"
mkdir -p "$WORK/pylibs"
python3 -m pip install --quiet --no-deps --target "$WORK/pylibs" "${PINNED_DEPS[@]}"
export PYTHONPATH="$WORK/pylibs${PYTHONPATH:+:$PYTHONPATH}"
python3 -c "import huggingface_hub, transformers, safetensors; print('deps huggingface_hub', huggingface_hub.__version__, 'transformers', transformers.__version__, 'safetensors', safetensors.__version__)"
BASE_DIR="$WORK/base"
ADAPTER_DIR="$WORK/adapter"
MERGED_DIR="$WORK/tuned-r3"

mkdir -p "$WORK"
# Adapter FIRST: fail-fast falsifier on the exact fetch path that crashed
# (small files, decoder path) before the 62 GB base download. Hash-checked.
echo "== fetch adapter first (falsifier) ($ADAPTER_REPO @ $ADAPTER_REVISION) =="
python3 - "$ADAPTER_REPO" "$ADAPTER_REVISION" "$ADAPTER_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(repo_id=repo, revision=rev, local_dir=out)
print("adapter downloaded to", out)
EOF
echo "$ADAPTER_SHA256  $ADAPTER_DIR/adapter_model.safetensors" | sha256sum -c - \
  || { echo "adapter sha256 mismatch — refusing to continue" >&2; exit 1; }
echo "adapter falsifier PASS (fetch + sha256)"

echo "== fetch base ($BASE_REPO @ $BASE_REVISION) =="
python3 - "$BASE_REPO" "$BASE_REVISION" "$BASE_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    snapshot_download(repo_id=repo, revision=rev, local_dir=out)
except Exception as e:
    raise SystemExit(f"base fetch failed ({e}). The base repo is public/ungated; "
                     "check network/revision pin, "
                     "or pre-stage the base at " + out) from e
print("base downloaded to", out)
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
  -p 8124:8124 -v "$BASE_DIR:/model:ro" "$VLLM_IMAGE" \
  /model --served-model-name nemotron-3.5-lightning --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto --enable-prefix-caching \
  --max-model-len 4096 --max-num-seqs 256 --port 8124

echo "== serve tuned (merged) on GPU 1:8128 =="
docker run -d --name eden-stage5-eval-tuned-r3-rerun --gpus "device=$TUNED_GPU" --shm-size 16g \
  -p 8128:8128 -v "$MERGED_DIR:/model:ro" "$VLLM_IMAGE" \
  /model --served-model-name tuned-nemotron-v1 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto --enable-prefix-caching \
  --max-model-len 4096 --max-num-seqs 256 --port 8128

echo "== wait for both servers =="
for port in 8124 8128; do
  for _ in $(seq 1 150); do
    if curl -sf --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then break; fi
    sleep 5
  done
  curl -sf --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null || {
    echo "server on $port never came up"
    docker ps -a || true
    echo "== docker logs base (tail 200) =="; docker logs --tail 200 eden-stage5-eval-base-rerun 2>&1 || true
    echo "== docker logs tuned (tail 200) =="; docker logs --tail 200 eden-stage5-eval-tuned-r3-rerun 2>&1 || true
    exit 1; }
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
