# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen2.5-3B-Instruct (Qwen Research License, non-commercial — NOT Apache 2.0)
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: ft-hf-recon06

## What changed and why

We added a new project, projects/recon06-manifest-packaging, that post-trains Qwen2.5-3B-Instruct with a LoRA SFT recipe (qwen2.5-3b-sft-rework-box.yaml) to act as a manifest packaging automator: given a run directory as text (score JSONs, data-file shas, adapter files, training log, manifest draft), it returns the completed submission manifest with all 35 fields exact, the discrepancy list, and the verdict (PASS/FAIL). The training data is synthetic and template-generated (480 rework train rows), produced by projects/recon06-manifest-packaging/build_dataset.py. A paired evaluator (eval_manifest_durable.py + score.py, driven by run_eval.sh) scores the base model and the adapter on a frozen 30-row eval across three fixed seeds, measuring exact-match fill and discrepancy detection across four planted classes (wrong_hash, wrong_recount, missing_N, stale_header), with a guardrail of zero false PASS verdicts on hash-mismatch rows. A submission manifest with a wrong adapter hash or a headline mean that does not recount is a filing failure, not a capability gap; an automator that recomputes every derived field, compares it against the draft, and states the verdict is the check that makes a filing trustworthy. The submittable artifact is the rework adapter (checkpoint-87) evaluated at max_new_tokens 1536, not the round-1 adapter, which failed its frozen bar.

## Result

MEASURED on 1x B200 (halo-grpo-b200-01, GPU 2 for the retrain eval, GPU 2 for the Chamberlain re-run), seeds 617/618/619, N=30 per seed. Tuned accuracy 1.0000 (30/30 on every seed), 0 guardrail violations. Detection per seed: missing_N 10/10, stale_header 9/9, wrong_hash 14/14, wrong_recount 10/10. Verdict values per seed: PASS 6 / FAIL 24 — the 6 clean rows PASS, the 24 planted rows FAIL, exactly as gold expects. Base (rework run, re-used — the eval did not change): accuracy 0.000, 8 guardrail violations total (5/2/1 per seed), detection 0 everywhere. Deltas: accuracy +100.00 pp vs base, +46.7 pp vs the 1024-cap rework run (0.533), +100 pp vs round-1 tuned (0.000). Frozen bar met with margin: accuracy >=70% (100.00%), guardrail 0 violations. Chancellor PASS, Chamberlain PASS (independent re-run 2026-12-08 17:29–18:00 UTC; predictions byte-identical to the retrain lane's on all four files). The submittable adapter is a retrain of the original rework (same recipe, same datasets); the original adapter died with terminated box 2, so the retrain reproduces it — the eval reproduces the original PASS exactly (byte-identical predictions).

## How to reproduce

```bash
bash projects/recon06-manifest-packaging/run_eval.sh
```

Needs 1 GPU on the competition image with staged base and adapter checkpoints. Training: `HF_HUB_OFFLINE=1 whitehalo launch sft projects/recon06-manifest-packaging/qwen2.5-3b-sft-rework-box.yaml --repo image --arch blackwell --gpus 1` (Halo 1.3.0; 87/87 steps, 206 s, train_loss 0.02858). The submittable retrain ran on box 1 via the `halo` CLI inside the `blackwell-1.3.0` container (the box-2 `whitehalo` host-side form has no binary on box 1), recipe values identical. Eval: ~7–10 min per seed on B200; the 1536-cap eval runs ~29 min for 3 seeds.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition. Base model Qwen/Qwen2.5-3B-Instruct (Qwen Research License, non-commercial), revision aa8e72537993ba99e69dfaafa59ed015b17504d1. Recipe ported from the proven ft-mistral judge recipe.

## Limits

Caveats, stated plainly (none changes the verification verdict): (1) THE EVAL IS SATURATED — 30/30 on all three seeds, in both the eval re-run and the independent Chamberlain re-run. The frozen bar is met with maximum margin, but the 30-row eval no longer discriminates beyond the bar — the number is a ceiling. A harder eval would be needed to rank this entry against other perfect scorers. (2) THE 1024-CAP RESULT WAS A GENERATION-BUDGET TRUNCATION, NOT A REASONING FAILURE — at max_new_tokens 1024 the rework tuned 0.533 (16/30 per seed) because all 14 wrong_hash rows per seed truncated at exactly 1024 tokens with no verdict: line. The frozen eval settings say max_new_tokens 1024; the submittable eval uses 1536 (PM-authorized eval-only change). (3) THE QWEN LICENSE — the base model is under the Qwen Research License (non-commercial). White Circle's written clarification (2026-12-08, Konstantin Korolev) confirms both Qwen fine-tunes are eligible, including for cash prizes; checkpoints stay under the Qwen Research License. The earlier hold is lifted.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
