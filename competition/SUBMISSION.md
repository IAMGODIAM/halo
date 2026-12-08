# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-3-4b-it
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: ft-gemma-13

## What changed and why

We added a new project, projects/recon13-structured-output, that post-trains Gemma-3-4b-it with a LoRA SFT recipe (train_trl.py, run via train_run2.sh) to emit exact, schema-valid JSON: given a task and an input text, it returns one JSON object with exact-match field values — a classify label, extracted entities, or a tool call with arguments. The training data is synthetic and template-generated (4,500 train rows), produced by projects/recon13-structured-output/generate_dataset.py. A paired evaluator (generate_predictions.py + eval.py, driven by run_eval.sh) scores the base model and the adapter on a frozen sealed 500-row eval across three fixed seeds, measuring fully-correct rate (valid JSON AND exact-match field values, no partial credit, no LLM judge) and parse-valid rate. Small models routinely break structured output — code fences around the JSON, wrong labels, wrong field values — and every broken output is a downstream failure. An adapter that makes a 4B model emit exact JSON 98.20% of the time turns structured output from a hope into a contract.

## Result

MEASURED on 1x B200 (halo-grpo-b200-02, GPU 6), seeds 617/618/619, N=500 per seed. Tuned fully-correct 98.20% (1,473/1,500), parse-valid 100.00% (1,500/1,500). Base fully-correct 27.73% (416/1,500), parse-valid 75.87%. Delta: fully-correct +70.47 pp, parse-valid +24.13 pp. Per-seed tuned 98.20% (491/500) on every seed; per-seed base 27.20% / 27.60% / 28.40%. Per-task tuned: classify 96.00% (576/600), entities 100.00% (450/450), toolcall 99.33% (447/450). Per-task base: classify 0.50% (1/600), entities 26.89% (121/450), toolcall 64.89% (292/450). Frozen bar met with margin on both legs: delta >= +20 pp (70.47 pp) AND tuned parse-valid >= 95% (100.00%). Second-seat recount MATCH (independent tally from the raw score JSONs; parse-validity re-derived from the raw predictions on all 3,000 rows). Chancellor-function verification PASS. Chamberlain independent re-run PASS (2026-12-08 09:35-10:05 UTC, box 2 GPUs 0 + 6): re-generated tuned predictions byte-identical to the lane's on all three seeds and base seed 617 byte-identical; Chamberlain scores byte-identical to the lane's scores on all four arms and the tuned aggregate identical.

## How to reproduce

```bash
bash projects/recon13-structured-output/run_eval.sh
```

Needs 1 GPU on the competition image with staged base and adapter checkpoints. Training: `bash projects/recon13-structured-output/train_run2.sh` (SFTTrainer API; 564/564 steps, 384.19 s, train_loss 0.1524). Eval: base generation ~519 s per seed, tuned ~819-851 s per seed on B200; total generation ~67 min for all six arms.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition. Base model google/gemma-3-4b-it (Gemma license), revision 093f9f388b31de276ce2de164bdc2081324b9767.

## Limits

Caveats, stated plainly (neither changes the verdict): (1) TUNED PREDICTIONS ARE BYTE-IDENTICAL ACROSS SEEDS — the same 491/500 on every seed, the same 9 misses (8 classify + 1 toolcall). At temperature 0.2 the tuned model is deterministic on this eval set, so the three seeds do not measure sampling variance. (2) THE EVAL IS A FIXED 500-ROW SYNTHETIC SET — templates are shared between train and eval splits (disjoint slot pools and eval-only phrasings, zero overlap verified), so 98.20% measures reliability on the frozen distribution, not on unseen real-world JSON tasks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
