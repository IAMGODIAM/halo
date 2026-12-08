# Fit try sequence — Chancellor Judge, Ministral prompt compression

Same four-question discipline as the ft-nemotron port, adapted to the
opt recipe. The fit test here is CPU-only: there is no GPU on this
box, so the GPU probe and the epoch are GPU-lane steps.

## The four questions

1. **Do the data adapt?** — `data/train.jsonl` (600 rows) compresses
   through `prompt_compress.py` and renders through the pinned
   template with the minimal system prompt.
2. **Do they adapt to the config?** — the opt recipe
   (`ministral-sft-opt.yaml`) matches the base recipe
   (`ministral-sft.yaml`) on everything except data processing
   (prompt compression, system prompt, max_length); the fit test
   asserts this field by field.
3. **Does the check pass?** — the adapter check runs on the module
   list before any training: the LoRA targets are dense-decoder
   attention + MLP modules and nothing that does not exist on
   Ministral (no mixer, no experts, no MTP head, no vision).
4. **Does the model train?** — the epoch runs and the adapter saves
   (GPU lane).

## Try sequence

| Step | What it proves | Command |
|------|----------------|---------|
| 0 | Preflight: compressed rows render, token lengths fit the lean max_length | `bash fit/run_fit_test.sh` (exit 0 = preflight passed, 2 = DOES_NOT_FIT, 1 = test failed) |
| 1 | GPU fit probe: a few real steps at the configured micro-batch | GPU lane, same exit codes |
| 2 | Check-only: 2 steps + 2 eval answers | GPU lane |
| 3 | Full epoch, base recipe | GPU lane |
| 4 | Full epoch, opt recipe, then the paired eval | GPU lane |

Run the steps in order. Do not skip the preflight: a row over the
lean max_length fails the run, and a recipe drift between base and
opt invalidates the paired comparison.

## Files

| File | Purpose |
|------|---------|
| `ministral-sft.yaml` | Base recipe (full prompts, pinned default system prompt, max_length 1024) |
| `ministral-sft-opt.yaml` | Lean recipe (compressed prompts, minimal system prompt, max_length 256) |
| `fit/fit_test.py` | The fit test (CPU preflight + recipe consistency + compression integrity) |
| `fit/run_fit_test.sh` | The fit test end-to-end |

## Base staging

The base is `mistralai/Ministral-3-8B-Instruct-2512` at pinned
revision `d2ff65a33fc5f72d77a65a2bc366feefd44ca320` (~16 GB).
The GPU lane stages it to `checkpoints/chancellor-judge-mistral-base/`
if it is not already there, and the trainer never re-stages it.

## Known limits

* Standalone trainer (Transformers/Torch), not the competition
  launcher's container — same host-stack deviation class as the
  ft-meta entry. The epoch receipt must record the actual environment.
* GPU step time and peak memory are NOT measured on this box and are
  NOT claimed anywhere in this entry; the CPU measurement is token
  counts only (see `evidence/token-measurements.json`).
