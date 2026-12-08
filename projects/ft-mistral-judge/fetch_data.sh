#!/usr/bin/env bash
# ft-mistral curl-based fetch (refactored retry #2).
# Why: fetch_data.sh failed twice on the box.
#   (1) It requests data/{split}.jsonl but the dataset repo carries the
#       files at root level (train/dev/eval.jsonl) — fixed in
#       fetch_data-fixed.sh.
#   (2) huggingface_hub 2.6.0 on this box cannot download at all: its
#       vendored httpx2 brotli decoder raises
#       "TypeError: process() takes no keyword arguments" on the first
#       file (train.jsonl, 0 bytes landed). This script switches the
#       transport to curl for both data and model, and pins both downloads
#       to the repos' current commit SHAs (recorded in REVISION files).
# Verification block is verbatim from fetch_data.sh (stdlib only).
set -euo pipefail
STAGING=/home/ubuntu/design-ft-mistral
DATA="$STAGING/data"
BASE="$STAGING/base"
HF_DATASET="IAmGodIAm/chancellor-judge-sft"
HF_MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
EXPECTED_EVAL_SHA256="f6df6fc8e0ff0dec2cff2d7f73e955b71969cbd9429bf42f18976aa43fe10d10"
mkdir -p "$DATA" "$BASE"

# --- Revisions (pinned) ------------------------------------------------------
DATA_REV=$(curl -fsSL "https://huggingface.co/api/datasets/${HF_DATASET}" | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])")
MODEL_REV=$(curl -fsSL "https://huggingface.co/api/models/${HF_MODEL}" | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])")
echo "dataset revision: $DATA_REV"
echo "model revision: $MODEL_REV"
echo "$DATA_REV" > "$DATA/REVISION.txt"
echo "$MODEL_REV" > "$BASE/REVISION.txt"

# --- Data: curl, revision-pinned --------------------------------------------
for split in train dev eval; do
  curl -fsSL --retry 3 -C - "https://huggingface.co/datasets/${HF_DATASET}/resolve/${DATA_REV}/${split}.jsonl" -o "$DATA/${split}.jsonl"
done

# --- Data: verify counts, schema, eval hash (verbatim from fetch_data.sh) ----
python3 - "$DATA" "$EXPECTED_EVAL_SHA256" <<'PY'
import hashlib, json, sys
from pathlib import Path
data, expected_eval = Path(sys.argv[1]), sys.argv[2]

def rows(name):
    p = data / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

train, dev, ev = rows("train"), rows("dev"), rows("eval")
assert len(train) == 600, f"train rows {len(train)} != 600"
assert len(dev) == 40, f"dev rows {len(dev)} != 40"
assert len(ev) == 15, f"eval rows {len(ev)} != 15"
for r in train:
    assert set(r) == {"prompt"} and len(r["prompt"]) == 2, "train row shape"
    assert r["prompt"][0]["role"] == "user" and r["prompt"][1]["role"] == "assistant", "train roles"
    json.loads(r["prompt"][1]["content"])  # assistant content is a JSON verdict
for r in ev:
    assert set(r) == {"id", "family", "case", "decision", "reason"}, "eval row shape"
    assert r["family"] in ("receipt", "schedule", "material"), "eval family"
got = hashlib.sha256((data / "eval.jsonl").read_bytes()).hexdigest()
assert got == expected_eval, f"eval.jsonl sha256 {got} != staged {expected_eval}"
print(f"data verified: train 600, dev 40, eval 15, eval sha256 {got}")
PY

# --- Base checkpoint: curl the sharded set (skip consolidated.safetensors,
#     a 17.8 GB duplicate of the 4 shards; the index file points at shards) ---
for f in config.json generation_config.json model.safetensors.index.json model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00003-of-00004.safetensors model-00004-of-00004.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja processor_config.json params.json tekken.json SYSTEM_PROMPT.txt README.md .gitattributes; do
  echo "downloading $f ..."
  curl -fsSL --retry 3 -C - "https://huggingface.co/${HF_MODEL}/resolve/${MODEL_REV}/${f}" -o "$BASE/${f}"
done

# --- Record revision + license from the fetched checkpoint -------------------
python3 - "$BASE" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
cfg = json.loads((base / "config.json").read_text())
print(f"model_type: {cfg.get('model_type')}")
print(f"architectures: {cfg.get('architectures')}")
print("license files present:", sorted(p.name for p in base.iterdir() if "LICENSE" in p.name.upper()))
PY
echo "fetch complete. Record the checkpoint revision + license in MANIFEST.md before firing SFT."
