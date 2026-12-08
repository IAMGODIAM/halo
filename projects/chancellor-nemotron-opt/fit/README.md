# Fit try sequence — Chancellor Judge, Nemotron prompt compression (opt-nemotron)

Adapted from the ft-nemotron port's fit/README.md. Same four-question
discipline, same exit codes, opt files.

## The four questions

1. **Do the data adapt?** — `data/train-compressed.jsonl` (600 rows)
   renders into prompt/answer pairs through the pinned template, with
   the assistant answers byte-identical to the full rows.
2. **Do they adapt to the config?** — the lean recipe
   (`nemotron-sft-opt.yaml`) names the base, the LoRA targets, the
   template, and the training hyper-parameters; the trainer reads
   them, it does not guess them.
3. **Does the check pass?** — the CPU preflight (`fit_test.py`)
   verifies the recipe, the compressed data's faithfulness, and that
   the measured compressed max fits `max_length`. The adapter check
   runs on the loaded model before any training, on the GPU box.
4. **Does the model train?** — the epoch runs and the adapter saves
   (GPU box only).

## Try sequence

| Step | What it proves | Command |
|------|----------------|---------|
| 0 | Preflight: recipe, compressed data, token lengths | `python fit/fit_test.py --root .` (CPU) |
| 1 | H100 fit: 6 steps at micro-batch 1 + grad checkpointing | GPU box only — NOT RUN here |
| 2 | Check-only: 2 steps + 2 eval answers | GPU box only — NOT RUN here |
| 3 | Full epoch on compressed prompts | `bash fit/run_epoch.sh` (GPU box only) |

Run the steps in order. Do not skip the fit test: a 30B model on a
smaller card will OOM mid-epoch and cost the whole run.

## Files

| File | Purpose |
|------|---------|
| `nemotron-sft-opt.yaml` | Lean recipe — same as the port's, except compressed data + max_length 256 |
| `fit/nemotron-sft-opt-h100fit.yaml` | H100 fit variant — batch 1, accum 16, grad checkpointing on |
| `fit/fit_test.py` | CPU preflight (exit 0 = OPT RECIPE VALID, 2 = DOES_NOT_FIT, 1 = test failed) |
| `fit/run_epoch.sh` | One epoch end-to-end (GPU only; stages the base, runs, verifies the adapter) |
| `fit/run_fit_test.sh` | CPU preflight + GPU gate |

## Base staging

The base is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at pinned
revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` (~65.8 GB, 14 shards).
`run_epoch.sh` stages it to `checkpoints/chancellor-judge-nemotron-base/`
if it is not already there, and the trainer never re-stages it. The
opt adapter saves to `checkpoints/chancellor-judge-nemotron-opt-h100fit/`
— a different directory from the ft-nemotron adapter, because the
training data differ.

## Known limits

* Standalone trainer (Transformers/Torch), not the competition
  launcher's container — same host-stack deviation class as the
  ft-meta entry. The epoch receipt must record the actual environment.
* Single GPU, no expert parallelism: the routed experts, the shared
  expert, the router, and the MTP head stay frozen (documented
  deviation from the Halo ep8 recipe, see the project README).
* The trainer (`train_epoch.py`) is the ft-nemotron port's trainer,
  shared — the opt entry contributes the data and the recipe, not a
  new trainer. If the port's trainer changes, re-run the preflight.
