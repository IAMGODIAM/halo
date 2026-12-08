# Chancellor Judge, Ministral prompt compression — draft submission notes

**Status: DRAFT. `final_review: false`. This submission is not filed.**

Track: `opt-mistral`. Entry: "Chancellor Judge, Ministral prompt
compression — faster/leaner SFT."

## What it is

A data-processing optimization for the Chancellor Judge SFT recipe
on Mistral Ministral 3 8B Instruct (`mistralai/Ministral-3-8B-Instruct-2512`,
revision `d2ff65a33fc5f72d77a65a2bc366feefd44ca320`). Same task, same
data, same verdict taxonomy, same scorer as the ft-meta entry and the
ft-nemotron port. The optimization compresses the prompt each
training example carries: a shorter judge instruction, compacted
evidence framing, and a minimal judge system line in place of the
template's ~538-token default system prompt.

## Why it is distinct

* **Different track and kind from ft-mistral** (Design desk): that
  entry is the post-training judge recipe on Ministral 3 8B — it
  trains the judge. This entry optimizes the training cost of that
  recipe. Different kind (opt vs ft), different object (training
  cost vs judge quality). The two recipes in this tree differ ONLY
  in data processing, so a paired comparison attributes any
  difference to the compression.
* **Different track/model from opt-nemotron**: the same method
  applied to the Nemotron judge family. Different track, different
  model, different tokenizer, different measured numbers.
* **Different kind and method from Verdict** (Design desk, White
  Circle GRPO Judge Game): a training game, not a prompt
  optimization.
* **Different from every other opt-\* claim** (opt-meta, opt-hf):
  different model family and a judge-prompt-specific method.
* The track difference is dispositive per the programme's own
  precedent: ft-mistral and Verdict share a base and a bench and are
  ruled distinct on track.

## What is different about this entry

Most optimization entries ask you to trust the saving. This one
files the measurement for it — and decomposes it honestly:

* **Three measured arms** (`evidence/token-measurements.json`):
  full 715.96, compressed 703.96, lean 177.96 mean tokens per
  rendered train example. The entry reports that the user-turn
  compression alone is -12.00 tokens (-1.7%) and the system-prompt
  replacement is the bulk of the saving, instead of implying the
  rewrite did the work.
* **A frozen metric, written before measuring**
  (`evidence/frozen-metric.md`), including a dated amendment made
  before the official run when a prototype showed the user-turn-only
  comparison was nearly vacuous.
* **A CPU guardrail** (`evidence/offline-baseline.json`): the
  naive-Bayes baseline scores 2/15 on the eval with full prompts
  and 2/15 with compressed prompts — the compression does not
  degrade it. The guardrail covers only the user-turn compression;
  the system change has no CPU guardrail and its judge-quality
  impact is unmeasured, stated here and in the manifest.
* **R4 hash-chained v3 receipts** for the measurement and guardrail
  runs (`evidence/receipts.jsonl`, checkpoint
  `evidence/checkpoint.json`, unsigned — it proves order only).

## Recipes

Base (`ministral-sft.yaml`): full prompts, pinned default system
prompt, max_length 1024, LoRA r64/alpha128 on attention + MLP,
1 epoch, lr 1e-4 cosine, seed 617. Lean (`ministral-sft-opt.yaml`):
identical except prompt compression enabled, minimal system prompt,
max_length 256 (set from the measured lean max of 186, not guessed).

## Results

**CPU-MEASURED (tokens). NOT MEASURED (GPU).** Mean tokens per
rendered train example: full 715.96 -> lean 177.96 (-538.00,
-75.1%); max seq len 724 -> 186. GPU step time, peak memory, and
judge quality are NOT measured and NOT claimed; the paired eval on
the GPU lane decides those.
