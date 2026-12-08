# Fit try sequence — Chancellor Judge, Nemotron port

Port of the ft-meta Chancellor fit/README.md (Sarah, IAMGODIAM/halo
projects/chancellor/fit/README.md). Same four-question discipline,
same exit codes, Nemotron files.

## The four questions

1. **Do the data adapt?** — `data/train.jsonl` (600 rows) renders into
   prompt/answer pairs through the pinned template.
2. **Do they adapt to the config?** — the recipe (`nemotron-sft.yaml`)
   names the base, the LoRA targets, the template, and the training
   hyper-parameters; the trainer reads them, it does not guess them.
3. **Does the check pass?** — the adapter check runs on the loaded
   model before any training: the LoRA targets landed on attention AND
   Mamba-mixer modules, nothing with `mtp`/`vision` in the name.
4. **Does the model train?** — the epoch runs and the adapter saves.

## Try sequence

| Step | What it proves | Command |
|------|----------------|---------|
| 0 | Preflight: data adapt, token lengths | `fit_test.py --preflight-only` |
| 1 | H100 fit: 6 steps at micro-batch 1 + grad checkpointing | `fit_test.py` (exit 0 = FITS, 2 = DOES_NOT_FIT, 1 = test failed) |
| 2 | Check-only: 2 steps + 2 eval answers | `train_epoch.py --check-only` |
| 3 | Full epoch | `run_epoch.sh` |

Run the steps in order. Do not skip the fit test: a 30B model on a
smaller card will OOM mid-epoch and cost the whole run.

## Files

| File | Purpose |
|------|---------|
| `nemotron-sft.yaml` | Frozen recipe (single-GPU adaptation, see README) |
| `fit/nemotron-sft-h100fit.yaml` | H100 fit variant — batch 1, accum 16, grad checkpointing on |
| `fit/train_epoch.py` | The trainer (one epoch + adapter check + check-only) |
| `fit/fit_test.py` | The fit test (exit 0/2/1 discipline) |
| `fit/run_epoch.sh` | One epoch end-to-end (stages the base, runs, verifies the adapter) |
| `fit/run_fit_test.sh` | The fit test end-to-end |

## Base staging

The base is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at pinned
revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` (~65.8 GB, 14 shards).
Both scripts stage it to `checkpoints/chancellor-judge-nemotron-base/`
if it is not already there, and the trainer never re-stages it.

## Known limits

* Standalone trainer (Transformers/Torch), not the competition
  launcher's container — same host-stack deviation class as the
  ft-meta entry. The epoch receipt must record the actual environment.
* Single GPU, no expert parallelism: the routed experts, the shared
  expert, the router, and the MTP head stay frozen (documented
  deviation from the Halo ep8 recipe, see the project README).
