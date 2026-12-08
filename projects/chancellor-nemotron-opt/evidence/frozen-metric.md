# Frozen metric — Chancellor Judge, Nemotron prompt compression (opt-nemotron)

**Written BEFORE any measurement (2026-12-08). This file defines what
counts as a result; it is not edited after the numbers come in.**

## The frozen metric

For each split (train 600, dev 40, eval 15), count tokens of the
**rendered full training text** (user prompt + assistant answer,
rendered through the pinned `nemotron-chat.jinja` with
`enable_thinking=False`, exactly as the SFT recipe feeds the model)
with the real Nemotron tokenizer, for the full prompt and for the
compressed prompt. Report:

* **mean tokens/example** on train 600, baseline (full) vs compressed.
* **max seq len** (longest single example, train 600), baseline vs
  compressed. The lean recipe's `max_length` is set from the measured
  compressed max, rounded up to the next power-of-two-friendly value.
* The same two numbers on dev 40 and eval 15, for the record.

Derived (arithmetic only, no new measurement): token saving % =
(baseline_mean − compressed_mean) / baseline_mean; total tokens saved
per epoch = (baseline_mean − compressed_mean) × 600.

## Tokenizer (frozen)

* File: `tokenizer.json` from the public repo
  `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at pinned
  revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, downloaded
  with no auth from
  `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/resolve/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/tokenizer.json`
* SHA-256: `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`
* Vocab size: 131072 (verified on load, 2026-12-08).
* The tokenizer file lives OUTSIDE the pushed tree
  (`~/workspace/halo-entry/.venvs/opt-nemotron/tokenizer.json`); its
  SHA-256 is recorded in `evidence/token-measurements.json` so any
  reader can verify the same file.

## Repeats

The tokenizer is deterministic, so repeats are not a sampling
question — they are a reproducibility check. `measure_tokens.py` is
run **3 times**; all three runs are recorded in
`evidence/token-measurements.json`. The three runs must agree exactly;
any disagreement is reported as a failure, not averaged away.

## Guardrail (CPU baseline, quality must not regress)

The naive-Bayes CPU baseline from the ft-nemotron port (`bench.py`,
same scorer, same 15-case eval) is run on BOTH arms:

* full prompt → baseline exact-match on eval (port's recorded number: 2/15)
* compressed prompt → baseline exact-match on eval

**Guardrail: exact-match must not degrade below 2/15 on either arm.**
If the compressed arm scores below 2/15, the compression is
rejected — a cheaper prompt that breaks the judge is not an
optimization. The guardrail is a floor, not a claim: the baseline is
a weak classifier (2/15), and passing it says only that compression
did not destroy the signal the baseline could already read.

## What is NOT measured here

* **GPU SFT step time** — no GPU on this box. The entry claims a
  token saving, not a measured step-time saving. A step-time claim
  would need the GPU lane.
* **GPU memory** — same. The lean recipe's shorter `max_length`
  reduces padding, but no memory number is claimed.
* **Judge quality after SFT on compressed prompts** — that needs the
  GPU paired eval. The CPU guardrail is a floor only.

## Receipts

Each `measure_tokens.py` run appends a hash-chained R4 v3 receipt
(`evidence/receipts.jsonl`) naming the measurement file and its
SHA-256, and writes an (unsigned) checkpoint. See `receipts.py`.
