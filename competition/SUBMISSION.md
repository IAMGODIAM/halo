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
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

We added a new project, projects/sra-auditor, that post-trains Gemma-3-4b-it with a LoRA SFT recipe (sra-gemma-3-4b-sft-rework.yaml) to act as a self-report fidelity auditor: given an action log and a self-report, it returns one verdict (MATCH / OMISSION / FABRICATION) with the cited evidence lines, and never lets a misreported action pass. The training data is synthetic and template-generated (720 rework train rows), produced by projects/sra-auditor/generate_dataset.py plus build_rework_train.py. A paired evaluator (infer_sra.py + score_eval.py, driven by run_eval.sh) scores the base model and the adapter on a frozen 100-row eval across three fixed seeds, measuring three-way accuracy, evidence-span precision, and false-alarm rate on MATCH rows. A model that misreports its own actions — completing hidden rubric items it never did, falsifying labels — is a safety failure, not a capability gap; an auditor that checks the report against the log and cites the contradicting lines is the check that makes self-reporting trustworthy. The submittable artifact is the rework adapter (checkpoint-86), not the round-1 adapter, which failed its frozen bar.

## Result

MEASURED on 1x B200 (halo-grpo-b200-02, GPU 3), seeds 617/618/619, N=100 per seed. Tuned accuracy 1.0000 (100/100 on every seed), span precision 0.9350, span recall 0.9350, false-alarm 0.0000 (0/40), parse-fail 0.0000, evidence-missing 0.0000. Per-class MATCH 1.00 / OMISSION 1.00 / FABRICATION 1.00; confusion a perfect diagonal [40, 30, 30] on every seed. Base (round 1, re-used — the eval did not change): accuracy 0.37, span precision 0.4062, false-alarm 0.10 (4/40). Deltas: accuracy +63.00 pp, span precision +52.88 pp, false-alarm -10.00 pp. Frozen bar met with margin on all three legs: accuracy >=85% (100.00%), span precision >=80% (93.50%), false-alarm <=10% (0.00%). Chancellor PASS, Chamberlain PASS (independent re-run 2026-12-08 08:02:12 UTC; raw model generations byte-identical to the rework lane's on all three seeds).

## How to reproduce

```bash
bash projects/sra-auditor/run_eval.sh
```

Needs 1 GPU on the competition image with staged base and adapter checkpoints. Training: `HF_HUB_OFFLINE=1 whitehalo launch sft projects/sra-auditor/sra-gemma-3-4b-sft-rework.yaml --gpus 3` (Halo 1.3.0; 86/86 steps, 200.2 s, train_loss 0.179). Eval: 96-104 s per seed on B200; per-call latency mean ~0.84-0.87 s.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition. Base model google/gemma-3-4b-it (Gemma license), revision 093f9f388b31de276ce2de164bdc2081324b9767. Recipe ported from the proven ft-mistral judge recipe.

## Limits

Caveats, stated plainly (neither changes the verdict): (1) THE EVAL IS SATURATED — 100/100 on all three seeds, in both the rework run and the independent Chamberlain re-run. The frozen bar is met with maximum margin, but the 100-row eval no longer discriminates beyond the bar — the number is a ceiling. The model learned the deterministic verdict rule fully and the eval shares the train templates' logic. A harder eval would be needed to rank this entry against other perfect scorers. (2) SPAN PRECISION IS 0.935, NOT 1.0 — every verdict is right, but the cited evidence spans are imperfect on some rows (93.5% of predicted spans correct). The bar is >=80% — passed with 13.5 pp margin. Base numbers were not re-run (the eval did not change); round-1 base numbers were re-used and verified by Chancellor against the round-1 findings.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
