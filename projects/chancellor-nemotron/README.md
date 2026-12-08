# Chancellor Judge, Nemotron port — with verifiable eval receipts

Track: **ft-nemotron**. Status: **NOT MEASURED — no GPU run yet.**
This project is submission-ready except for the numbers: the port is
built, the holdout is frozen, the tests pass locally, and the GPU
steps (fit test, epoch, paired eval, adapter publish) are blocked on
the Lambda API key and the Hugging Face token. Do not claim any score
from this entry until the paired eval has run.

## What this is

A port of the ft-meta Chancellor Protocol Judge (Sarah, IAMGODIAM/halo
`projects/chancellor/`) to NVIDIA Nemotron 3.5 Lightning
(`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, pinned revision
`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`). Same task, same data,
same verdict taxonomy, same scorer — a different model family, so the
paired comparison holds the recipe constant across families.

The product is not the score. It is **verifiability of the score**:
R4 hash-chained v3 receipts for every eval run, a fail-closed rerun
resolver, filed per-seed metrics, and an independent-label holdout
scored and reported. A judge that cannot prove its own numbers is a
claim, not a measurement.

## Files

| File | Purpose |
|------|---------|
| `infer.py` | Paired base/adapter inference (AutoModelForCausalLM, thinking off) |
| `bench.py` | Scorer — reused verbatim from the ft-meta entry |
| `dataset.py` | Task prompt + training generator — reused verbatim |
| `nemotron-chat.jinja` | The Hub chat template verbatim at the pinned revision |
| `nemotron-sft.yaml` | Frozen SFT recipe (single-GPU adaptation) |
| `fit/nemotron-sft-h100fit.yaml` | H100 fit variant (batch 1, accum 16, grad ckpt on) |
| `fit/train_epoch.py` | One epoch + adapter check + check-only |
| `fit/fit_test.py` | Fit test (exit 0 = FITS, 2 = DOES_NOT_FIT, 1 = test failed) |
| `fit/run_epoch.sh`, `fit/run_fit_test.sh` | End-to-end runners |
| `fit/README.md` | The fit try sequence |
| `run_eval.sh` | Paired eval, one seed (carries the rerun-resolver fix) |
| `run_paired_eval.sh` | Paired eval driver: 3 seeds x 2 sets + receipts |
| `receipts.py` | R4 v3 hash-chained receipts + RFC 9162 checkpoints |
| `test_receipts.py`, `test_nemotron.py` | CPU test suites |
| `data/train.jsonl` (600), `data/dev.jsonl` (40), `data/eval.jsonl` (15) | Shared splits (ft-meta entry) |
| `data/holdout.jsonl` (40) + `data/HOLDOUT-README.md` | Independent holdout, frozen before training |
| `evidence/` | Offline baseline, per-seed metrics, receipts, checkpoint |

## The port, in one paragraph

Lightning is a plain causal LM (NemotronHForCausalLM, 31.6B params:
29.4B routed experts + 1.3B MTP head; 52 layers — 23 Mamba-2, 23 MoE,
6 attention), not a vision-language model, so `infer.py` and the
trainer use `AutoModelForCausalLM` instead of the Glimmer entry's
image-text class. The Hub template is pinned verbatim and rendered
with `enable_thinking=False` (the generation prompt opens
`<|im_start|>assistant\n<think></think>` and the model answers
directly — the analogue of the Glimmer entry's `reasoning_effort='low'`).
The template injects nothing volatile (no date/today), unlike the
Glimmer template, which stamps the day. LoRA r64/alpha128 targets
attention (q/k/v/o) + Mamba mixer (in/out_proj) only; the routed
experts, the shared expert, the router, and the MTP head stay frozen
(see "Deviations" below). Sampling, seeds, output shape, and the
strict verdict parser are unchanged, so the paired numbers compare on
the same 15 eval cases with the same harness.

## Deviations from the Halo ep8 LoRA recipe — stated, not hidden

The Halo recipe (`examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml`)
trains on 8 GPUs with native grouped expert-LoRA (up_proj/down_proj
peeled into the EP layers). This port runs on a single GPU with no EP
machinery, so it LoRAs attention + Mamba mixer only and leaves the
experts frozen. The MTP head (270 `mtp.*` keys) is excluded from
training and from the adapter export (the upstream ignore list drops
it; no `mtp_loss_weight` means exports exclude `mtp.*`). LoRA is
r64/alpha128 (the ft-meta entry's shape), not the ep8 recipe's
r32/alpha64 — the paired comparison holds the recipe constant across
the two model families. `max_length` is 1024 (the ft-meta shape), not
16384 — the judge rows are short; the fit test's preflight measures
the real token lengths. The trainer and the fit test both assert the
matched adapter set contains attention AND mixer modules and nothing
with `mtp`/`vision` in the name.

## The rerun-resolver fix (carried over)

`run_eval.sh` carries Wabi's rerun-resolver fix verbatim (public
commit `3340d9f7`, from halo-private `fe61d805`): a staged base is
valid only if it holds the complete weight set (14 shards + index)
AND the tokenizer AND the config — a directory holding only
`config.json` is NOT a valid base and fails closed. The live hole it
closes: the old `valid_base` checked `config.json` only, and a
fixture base holding only `config.json` was selected as `[staged]`,
exit 0. The Hub download also passes explicit `token=False`.

## The independent holdout

`data/holdout.jsonl`: 40 cases, 8 families x 5, hand-authored and
frozen 2026-12-07 BEFORE any training (see `data/HOLDOUT-README.md`).
Cases AND labels are independent of the training generator's policy:
new domains (permit, invoice, contract, refund, grant, payroll,
shipment, license), labels assigned by hand as a judge under the
prompt's stated precedence. The ft-meta holdout's flaw — labels from
the generator's deterministic policy — is the one this holdout does
not repeat. The test suite verifies 0 exact-text overlap with
train/dev/eval and a balanced 8-per-verdict split.

## Run order (GPU box)

1. `bash fit/run_fit_test.sh` — exit 0 = FITS, 2 = DOES_NOT_FIT, 1 = test failed.
2. `bash fit/run_epoch.sh` — one epoch, adapter verified loadable.
3. `bash run_paired_eval.sh --adapter-dir checkpoints/chancellor-nemotron-h100fit`
   — 3 seeds x 2 sets, per-seed metrics + receipts under `evidence/`.
4. Publish the adapter to `IAmGodIAm/chancellor-judge-nemotron-lora`,
   record the revision in `competition/submission.yaml`.
5. Sign the receipt checkpoint locally (`receipts.py checkpoint
   --sign-key <key>`) — the key never leaves this box.

## Measured results

NOT MEASURED. No GPU run has happened. The numbers below are the
placeholders the paired eval will replace; they are blank until then.

* Offline naive-Bayes baseline (CPU, `bench.py`): see
  `evidence/offline-baseline.json` (computed locally, no GPU).
* Paired base vs adapter, seeds 617/618/619, 15-case eval: **not run**.
* Independent holdout, 40 cases, 3 seeds: **not run**.
* Adapter: **not published**.

## Known limits

* Standalone trainer (Transformers/Torch), not the competition
  launcher's container — same host-stack deviation class as the
  ft-meta entry. The epoch receipt must record the actual environment.
* Single GPU, no expert parallelism (see Deviations).
* Receipt checkpoint is unsigned until signed locally (see receipts.py
  — the signing-key custody decision is open, named in the AAR).
* `final_review: false`. This entry is not filed.
