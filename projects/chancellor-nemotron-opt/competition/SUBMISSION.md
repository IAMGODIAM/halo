# Chancellor Judge, Nemotron faster/leaner — draft submission notes

**Status: DRAFT. `final_review: false`. This submission is not filed.**

Track: `opt-nemotron`. Category: `data-processing`. Entry:
"Chancellor Judge, Nemotron faster/leaner".

## What it is

Prompt compression for the Chancellor Judge Nemotron SFT recipe.
Same base, same LoRA, same data, same scorer as the ft-nemotron
port — the judge's prompt is compressed to a shorter equivalent so
each training example costs fewer tokens: 189.96 -> 179.96 mean
tokens/example on train 600 (5.26% saved, 6,000 tokens per epoch),
max 198 -> 188, lean max_length 256. The object is training cost,
not judge quality.

## What is different about this entry

* **A measured token saving, not a claimed speedup.** The numbers
  come from the real Nemotron tokenizer (SHA-256 recorded), 3 runs,
  all agreeing exactly, filed with hash-chained R4 v3 receipts.
  No GPU step-time or memory number is claimed — those need the GPU
  lane and are stated as unmeasured.
* **The guardrail is honest about what it proves.** The CPU
  naive-Bayes baseline scores 3/15 on the full prompt and 3/15 on
  the compressed prompt (0 false accepts both arms) — compression
  changed no prediction. The baseline is weak; passing is a floor,
  not a quality claim.
* **The compression is fail-closed and tested.** It only ever
  rewrites the one prompt it knows (unknown prompts raise), it is
  idempotent, every verdict label and reason label survives, and the
  assistant answers are byte-identical — the SFT targets never change.
* **Distinct by construction.** opt-nemotron is unclaimed; the entry
  differs in kind and object from Shalom's ft-nemotron (judge
  quality), in model and task from opt-meta and opt-hf, and in task
  from the Sawdust Reframe Optimizer.

## Recipe

Base: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision
`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`). LoRA r64/alpha128,
attention (q/k/v/o) + Mamba mixer (in/out_proj) only, 1 epoch,
effective batch 16, lr 1e-4 cosine, max_length 256, seed 617.
Template: the Hub template verbatim, rendered with thinking off.
Dataset: the Chancellor judge SFT data (600 train / 40 dev / 15
eval) — the optimization is judge-prompt-specific, so FineWeb does
not exercise the judge prompt structure.

## Results

**CPU-measured:** train mean 189.96 -> 179.96 tokens/example
(5.26% saved), max 198 -> 188; dev 190.07 -> 180.07; eval 178.53
-> 169.53. Guardrail 3/15 both arms. **NOT MEASURED:** GPU SFT
step time, GPU memory, judge quality after SFT on compressed
prompts. The manifest's GPU result fields are null until the GPU
paired run. Nothing in this submission claims a number that was not
measured.
