# ft-inkling — Inkling-2-Mini learns to judge (White Circle Halo Competition)

**Status: FINAL — final_review: true. Sole ft-inkling nominee (Chairman-approved slate 2026-12-12). Writeup: https://huggingface.co/spaces/IAmGodIAm/ft-inkling-writeup**

- Best-use tracks: nebius

## What it is

A LoRA adapter that teaches thinkingmachines/Inkling-2-Mini to act as an independent workflow
adjudicator (the Chancellor Judge): given a case, it returns only a JSON verdict and reason —
no thinking trace. Track ft-inkling, branch `ft-inkling`, base commit
`b33183caa566f75af85d7d9d71b53f28ac91bd47`.

## Numbers (measured, frozen eval, seeds 617/618/619)

- N per seed: bench 15/seed × 3, holdout 40/seed × 3.
- Base Mini: bench 3.33/15 (4, 3, 3), holdout 5.67/40 (4, 5, 8).
- Tuned: bench **13.00/15** (13, 13, 13), holdout **38.33/40** (38, 38, 39).
- Deltas: bench +9.67/15 (+64.4 pp), holdout +32.67/40 (+81.7 pp).
- Per-seed 95% Wilson intervals: tuned bench 13/15 → [62.12%, 96.26%] (all three seeds);
  tuned holdout 38/40 → [83.50%, 98.62%] (617/618), 39/40 → [87.12%, 99.56%] (619);
  base bench 4/15 → [10.90%, 51.95%], 3/15 → [7.05%, 45.19%];
  base holdout 4/40 → [3.96%, 23.05%], 5/40 → [5.46%, 26.11%], 8/40 → [10.50%, 34.76%].
- Headline deltas, Newcombe 95% intervals, EXPLICITLY LABELED pooled-across-seeds:
  bench [45.41, 76.43] pp; holdout [72.65, 87.32] pp.
- False accepts 0 in all 12 cells; tuned invalid 0 in all 6 tuned cells.
- Overlap (Chamberlain): 0 exact, 0 near-duplicate vs the 600-row train set; highest
  best-Jaccard 0.239 bench / 0.220 holdout.
- Disclosure: the eval sets are templated synthetic Judge cases from the same generator family
  as the train set.

## Verification

- Coordinator PASS + Chancellor PASS (12/12 recount MATCH, headline arithmetic CORRECT) +
  Chamberlain PASS (0.00 pp on both sets; predictions byte-identical). Frozen bar PASS.
- Adapter published: `IAmGodIAm/inkling-2-mini-chancellor-judge` (PUBLIC, head
  `c3425e30a689bbaf20e84e2d15e9490a46172a83`); `adapter_model.safetensors` 15,471,984 B,
  SHA256 `b182414031c07716a3f265bda9d445f5dbb872f5b7df4ae3f1ce8c5fe387c8f4` — verified by
  unauthenticated read-back 2026-12-10.
- Dataset: existing public `IAmGodIAm/chancellor-judge-sft` (no new dataset repo).

## Files in this branch

- `competition/submission.yaml` — manifest (final_review: true; X post filed)
- `competition/WRITEUP.md` — full writeup with per-seed intervals, overlap, and disclosure
- `projects/ft-inkling-judge/` — frozen recipe, eval harness, scorer, data, runs, Chamberlain re-run

## Filing

Filed final 2026-12-12. Repaired eval driver applied (pinned revisions, per-cell scoring).

Acknowledgment: Rules read and accepted by: @IAMGODIAM, 2026-12-05.
