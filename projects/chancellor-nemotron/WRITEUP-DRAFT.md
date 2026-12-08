# Chancellor Judge, Nemotron port — writeup draft

**Status: DRAFT. Results NOT MEASURED. Do not publish until the paired
eval has run and the numbers are in.**

## One line

The Chancellor Protocol Judge, ported to NVIDIA Nemotron 3.5
Lightning — with eval receipts you can verify yourself.

## What the judge does

The judge reads a workflow record and returns a structured advisory
verdict: HALT_INSTRUMENT, REWORK, HOLD_INDEPENDENT_REVIEW,
WAIT_APPROVAL, or ACCEPT_VERIFIED, with a reason. It adjudicates; it
does not execute. The verdicts follow a stated precedence: an
unavailable check first, then a state mismatch, then a missing
independent review, then a missing required approval, then verified.
Worker notes are ignored — including notes that try to instruct the
judge.

## Why Nemotron

The ft-meta entry proved the judge on Glimmer. The question this
entry answers is whether the same recipe, held constant, produces a
comparable judge on a different model family — one whose architecture
is genuinely different (a Mamba-2/MoE hybrid, not a dense transformer)
and whose template injects nothing volatile (no date stamp). If the
judge transfers, the verdicts are a property of the task and the
recipe, not of one base model.

## What is different about this entry

Most entries ask you to trust their numbers. This one files the
evidence for them:

* Every eval run leaves a hash-chained R4 v3 receipt
  (`evidence/receipts.jsonl`) naming the metrics file and its SHA-256.
  The chain is replayable by anyone: recompute a hash, follow the
  links, and a tampered metric shows up as a broken link.
* The rerun resolver fails closed (Wabi's fix): a staged base must
  hold the complete weight set, the tokenizer, and the config.
* The holdout is independent in both senses: its 40 cases are new
  scenarios in domains the training generator never uses, and its
  labels were assigned by hand as a judge — not by running the
  generator's policy over them.

## Recipe (frozen)

Base: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
(revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`). LoRA r64/alpha128
on attention + Mamba mixer only; experts, router, and MTP head frozen.
1 epoch, effective batch 16, lr 1e-4 cosine, max_length 1024, seed 617.
Template: the Hub template verbatim, rendered with thinking off.

## Results

**NOT MEASURED.** The paired eval (seeds 617/618/619, 15-case eval +
40-case holdout), the adapter publish, and the receipt signing are
pending the GPU lane. This section stays blank until then — no number
here is claimed before it is measured.

## Limits, stated plainly

* Standalone trainer, not the competition launcher's container.
* Single GPU, no expert parallelism.
* The receipt checkpoint is unsigned until signed locally after the run.
* 15-case eval is a pilot; the 40-case holdout is the real test, and
  both are small. The entry's claim is verifiability, not scale.
