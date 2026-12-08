# Chancellor Judge, Nemotron port — draft submission notes

**Status: DRAFT. `final_review: false`. This submission is not filed.**

Track: `ft-nemotron`. Entry: "Chancellor Judge, Nemotron port — with
verifiable eval receipts."

## What it is

A port of the ft-meta Chancellor Protocol Judge to NVIDIA Nemotron 3.5
Lightning (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`,
revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`). Same task, same
data, same scorer — a different model family, with the recipe held
constant so the paired comparison is across families, not across
recipes.

## What is different about this entry

The product is verifiability of its own scores:

* **R4 hash-chained v3 receipts** for every eval run
  (`evidence/receipts.jsonl`), with an RFC 9162 Merkle checkpoint.
  Tamper with a metric and the chain breaks; drop a run and the link
  breaks. The checkpoint is signed locally after the run — the
  signing key never travels to the GPU box.
* **A fail-closed rerun resolver** (`run_eval.sh`, Wabi's fix,
  public commit `3340d9f7`): a staged base is valid only with the
  complete weight set, tokenizer, and config. A directory holding
  only `config.json` is not a base.
* **Filed per-seed metrics** for all three seeds (617/618/619), on
  both the 15-case eval and the 40-case holdout.
* **An independent-label holdout** (40 cases, 8 families x 5),
  hand-authored and frozen before training, with cases AND labels
  independent of the training generator's policy. The ft-meta
  holdout's labels came from the generator; this one does not repeat
  that flaw.

## Recipe

LoRA r64/alpha128, attention (q/k/v/o) + Mamba mixer (in/out_proj)
only, 1 epoch, effective batch 16, lr 1e-4 cosine, max_length 1024,
seed 617. Single GPU, no expert parallelism: the routed experts, the
shared expert, the router, and the MTP head stay frozen (documented
deviation from the Halo ep8 recipe — see the project README).

## Results

**NOT MEASURED.** No GPU run has happened. The paired eval (3 seeds,
eval + holdout), the adapter publish, and the receipt signing are all
pending the GPU lane. The manifest's result fields are null until
then. Nothing in this submission claims a number that was not measured.
