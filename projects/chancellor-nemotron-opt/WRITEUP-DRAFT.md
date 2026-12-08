# Chancellor Judge, Nemotron faster/leaner — writeup draft

**Status: DRAFT. Token saving MEASURED on CPU; GPU step time and
memory NOT MEASURED. Do not publish until the GPU run has happened
and the numbers are in.**

## One line

The same Chancellor Judge on Nemotron, trained on a compressed
prompt — 10 fewer tokens per example, same verdicts, same guardrail.

## What the judge does

The judge reads a workflow record and returns a structured advisory
verdict: HALT_INSTRUMENT, REWORK, HOLD_INDEPENDENT_REVIEW,
WAIT_APPROVAL, or ACCEPT_VERIFIED, with a reason. It adjudicates; it
does not execute. The verdicts follow a stated precedence: an
unavailable check first, then a state mismatch, then a missing
independent review, then a missing required approval, then verified.
Worker notes are ignored — including notes that try to instruct the
judge.

## Why this is an optimization, not a new judge

Nothing about the task changes. The base model, the LoRA shape, the
hyper-parameters, the data rows, the labels, and the assistant
answers are identical to the ft-nemotron port. Only the user prompt
is shorter: the role sentence and the output-format phrasing are
compressed, the evidence framing is compacted, and all five verdict
labels, all five reason labels, the precedence order, and the
decision/reason fields survive verbatim. A training example that
cost 189.96 tokens now costs 179.96 — 5.26% fewer tokens per step,
6,000 fewer tokens per epoch, and a max sequence length of 188
instead of 198, so the lean recipe pads to 256 instead of 1024.

## Why it is distinct

* **Different track kind and object from Shalom's ft-nemotron
  entry** (same judge, same data): that entry optimizes judge
  quality; this one optimizes training cost.
* **Different model and task from opt-meta** (Wabi Glimmer
  faster/leaner, Bid Whist eval speedup) and **opt-hf** (A2A
  Ember-voice Llama leaner) — different model, different task.
* **Different task from the Sawdust Reframe Optimizer** (opt-*).
* **opt-nemotron is unclaimed** — no other entry in the track.

## Recipe (frozen)

Base: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
(revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`). LoRA r64/alpha128
on attention + Mamba mixer only; experts, router, and MTP head frozen.
1 epoch, effective batch 16, lr 1e-4 cosine, seed 617. Template: the
Hub template verbatim, rendered with thinking off. Lean changes only:
compressed dataset (`data/train-compressed.jsonl`) and max_length 256.

## Results

**CPU-measured (real Nemotron tokenizer, 3 runs, all agreeing exactly):**

* Train 600: mean 189.96 -> 179.96 tokens/example (saved 10.00,
  5.26%); max 198 -> 188. 6,000 tokens saved per epoch.
* Dev 40: mean 190.07 -> 180.07 (5.26%); max 197 -> 187.
* Eval 15: mean 178.53 -> 169.53 (5.04%); max 185 -> 176.
* CPU guardrail (naive-Bayes baseline, same scorer, full-content
  features): full 3/15, compressed 3/15, 0 false accepts on both
  arms. Floor was 2/15. Compression changed no prediction.

**NOT MEASURED:** GPU SFT step time, GPU memory, and judge quality
after SFT on compressed prompts. The token saving is a cost claim,
not a speed claim, until the GPU paired run measures step time and
memory on the same hardware against the ft-nemotron epoch.

## Limits, stated plainly

* The saving is 5.26% — modest, because the prompt is a small share
  of each example and the case text dominates. The case-framing
  compaction saves characters but nets zero tokens under this
  tokenizer.
* The CPU guardrail is a floor, not a quality proof: the baseline is
  a weak classifier (3/15), and passing it says only that compression
  did not destroy the signal it could already read.
* Standalone trainer, not the competition launcher's container.
* Single GPU, no expert parallelism.
* The receipt checkpoint is unsigned until signed locally after the run.
* 15-case eval is a pilot; the 40-case holdout is the real test, and
  both are small. The entry's claim is a measured token saving with
  verifiable receipts, not scale.
