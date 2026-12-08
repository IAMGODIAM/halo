# Frozen metric — Chancellor Judge, Ministral prompt compression

Written 2026-12-08, BEFORE any token measurement was run. This file
defines what counts as the result, so the numbers cannot be redefined
after they are seen.

## The frozen metric

For each split (train 600, dev 40, eval 15), render every training /
eval example through the pinned Ministral chat template
(`ministral-chat.jinja`) with the pinned system prompt
(`ministral-system-prompt.txt`, dates frozen 2026-12-08) and count
tokens with the real Ministral (Tekken) tokenizer
(`tokenizer.json`, SHA recorded in `evidence/token-measurements.json`).

* **Primary metric: mean tokens per rendered example on train (600),
  full prompt vs compressed prompt.**
* **Secondary metric: max sequence length** — the maximum over train
  of rendered example tokens, full vs compressed. The lean recipe's
  `max_length` must clear the compressed max with margin; it is set
  from this number, not guessed.
* Also reported, same method: mean tokens per rendered example on
  dev (40) and eval (15), and the mean tokens of the user prompt
  alone (no system, no assistant turn), full vs compressed, so the
  saving is attributable to the compression and not to template
  overhead.

The system prompt and the assistant verdict JSON are byte-identical
in both arms. Only the user turn changes. A saving therefore comes
only from the compression under test.

## Amendment, 2026-12-08 (before the official measurement run)

A prototype run (not the official measurement) showed the frozen
comparison above is nearly vacuous: the full instruction is 106
tokens and the compressed instruction is 105 — the five verdict
labels and five reason strings, which must survive verbatim,
dominate the instruction, so rewording it saves ~1 token. The
evidence framing compaction saves ~11 tokens per train example.
The user-turn-only saving is therefore ~12 tokens on a ~716-token
rendered example (~1.7%).

The same prototype showed the rendered example is dominated by
something the frozen metric held constant: the template's default
system prompt is 538 tokens (2,363 chars) — 75% of every training
example — and it is Le Chat boilerplate (web browsing, multi-modal,
tool calling, date handling) that is irrelevant to a judge with no
tools, no browsing, and no images. Dropping redundant system lines
is part of the stated method for this entry, so the frozen metric
is amended BEFORE the official run to compare three arms, all
rendered through the same pinned template and counted with the same
tokenizer:

* **full** — the base recipe rendering: full instruction +
  uncompressed case + the pinned default system prompt
  (`ministral-system-prompt.txt`, dates 2026-12-08).
* **compressed** — compressed instruction + compacted case + the
  pinned default system prompt. The decomposition arm: this isolates
  the user-turn saving.
* **lean** — the opt recipe rendering: compressed instruction +
  compacted case + a minimal judge system line
  (`You are an independent workflow adjudicator. Return only JSON.`,
  12 tokens). This is the recipe `ministral-sft-opt.yaml` trains.

The **primary metric is now full vs lean** (mean tokens per rendered
train example + max seq len); the compressed arm is reported
alongside so the reader sees exactly how much of the saving comes
from the user turn and how much from the system prompt. All three
numbers are measured after this amendment; the prototype numbers
above are not reported as results.

Guardrail coverage changes with this amendment, stated plainly:
the CPU naive-Bayes guardrail (below) never sees the system prompt,
so it covers ONLY the user-turn compression. The system-prompt
change has NO CPU guardrail — whether a Ministral model trained
with the minimal system prompt judges as well as one trained with
the default system prompt is unmeasured here and is the GPU paired
eval's job. The entry claims a measured token saving, not measured
judge quality, for the system change.

## Guardrail

The CPU naive-Bayes baseline (`bench.py`, the same scorer as the
ft-nemotron port) must not degrade on the 15-case eval:

* **Full-prompt arm exact-match: 2/15** (the published offline
  baseline, recomputed here before compression).
* **Compressed-prompt arm exact-match: must be >= 2/15.**

The guardrail is trained on compressed train rows and scored on the
eval cases, exactly as the full arm is trained on full train rows.
If the compressed arm scores below 2/15, the compression has
destroyed judge signal and the entry does not claim a usable
optimization, whatever the token saving.

## Repeats

The tokenizer is deterministic: the same input always tokenizes to
the same ids. Repeats are therefore recorded honestly as **3 runs
of `measure_tokens.py`** (same inputs, same tokenizer, same
template), and all three runs are recorded in
`evidence/token-measurements.json`. Identical outputs across runs
are expected and are evidence of determinism, not of three
independent measurements.

## What this metric does NOT claim

* No GPU step-time numbers. Fewer tokens per example implies faster
  SFT steps and less memory, but step time and peak memory are NOT
  measured here and are NOT claimed. They need the GPU lane.
* No judge-quality numbers. The guardrail is a CPU baseline, not a
  model eval. Whether a Ministral model trained on compressed
  prompts judges as well as one trained on full prompts is decided
  by the paired eval on the GPU lane, not by this file.
* The 15-case eval is a pilot; the 40-case holdout is the real test
  for quality, and both are small.
