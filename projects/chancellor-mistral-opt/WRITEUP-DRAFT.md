# Chancellor Judge, Ministral prompt compression — writeup draft

**Status: DRAFT. Token counts MEASURED on CPU with the real Ministral
tokenizer. GPU step time, memory, and judge quality NOT MEASURED. Do
not publish until the paired eval has run and the numbers are in.**

## One line

Training the Chancellor Judge on Ministral costs 716 tokens per
example — 538 of them Le Chat boilerplate. This entry cuts it to 178.

## What the optimization does

The judge reads a workflow record and returns a structured advisory
verdict: HALT_INSTRUMENT, REWORK, HOLD_INDEPENDENT_REVIEW,
WAIT_APPROVAL, or ACCEPT_VERIFIED, with a reason. Training it on
Ministral renders each example through the model's chat template —
and the template, when no system message is passed, injects a
~538-token default system prompt (web browsing, multi-modal, tool
calling, date handling) and stamps the current date into it. The
judge has no tools, no browsing, and no images.

The optimization, in two parts:

1. **Compress the judge's user prompt.** The instruction is
   rewritten shorter; the four generated fact sentences become
   key/value pairs (`Independent reader available: yes.` ->
   `check: yes.`) with the VALUES unchanged. Every verdict label
   and every reason string survives verbatim, the precedence order
   survives, and the assistant verdict JSON is byte-identical.
   Prose cases the compactor cannot parse (the eval and holdout
   cases) are left untouched.
2. **Replace the default system prompt with one judge line.**
   `You are an independent workflow adjudicator. Return only JSON.`
   (12 tokens). The judge instruction itself stays in the user turn
   in full — nothing task-relevant is dropped.

## Why Ministral

The ft-mistral entry (Design desk) is the post-training entry: the
judge recipe on Ministral 3 8B. This entry is its optimization
counterpart — same base model, same data, same task, different kind
(opt vs ft) and different object: this entry optimizes the training
cost of that recipe rather than the judge quality. The two recipes in
this tree differ ONLY in data processing (prompt compression, system
prompt, max_length), so a paired comparison attributes any difference
to the compression. The opt-nemotron entry applies the same method
to the Nemotron judge family; this entry applies it to Ministral,
with a different tokenizer and different measured numbers.

## Results (CPU-measured)

Mean tokens per rendered training example (train, 600 rows), counted
with the real Ministral (Tekken) tokenizer through the pinned
template; three runs agree exactly:

* full (base recipe): **715.96**, max 724
* compressed (user turn only): **703.96**, max 712 (-12.00, -1.7%)
* lean (opt recipe): **177.96**, max 186 (**-538.00, -75.1%**)

Dev (40): 716.08 -> 178.07. Eval (15): 704.53 -> 177.53. The
instruction rewrite itself saves ~1 token — the labels that must
survive verbatim dominate the instruction — and the entry reports
that instead of implying the rewrite did the work. The system-prompt
replacement is the bulk of the saving.

CPU guardrail (naive-Bayes baseline, 15-case eval): full 2/15,
compressed 2/15 — the compression does not degrade the baseline.
The guardrail cannot see the system prompt, so it says nothing
about the system change.

## Limits, stated plainly

* GPU step time and peak memory are NOT measured and NOT claimed.
  Fewer tokens and a 4x shorter max_length (1024 -> 256) imply
  faster steps and less memory, but the numbers need the GPU lane.
* Judge quality of the minimal-system-prompt model is NOT measured.
  The paired eval on the GPU lane decides whether the cheaper model
  still judges as well.
* 15-case eval is a pilot; the 40-case holdout is the real test, and
  both are small. The entry's claim is a measured token saving, not
  scale and not quality.
