# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen2.5-3B-Instruct
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

We added a new project, projects/recon15-verifier, that post-trains Qwen2.5-3B-Instruct with a LoRA SFT recipe to act as a tool-failure verifier: given a tool call, its result, and a claimed failure, it returns one verdict (TRUST / RETRY / ABSTAIN / SWITCH-TOOL) with a reason, and never invents a failure that did not happen. The training data is synthetic and template-generated (600 train rows), produced by projects/recon15-verifier/generate_dataset.py. A paired evaluator (generate_predictions.py + eval.py, driven by run_eval.sh) scores the base model and the adapter on a frozen 60-row eval across three fixed seeds, measuring fabrication rate and correct-recovery rate. An agent that hallucinates tool failures retries work that succeeded, abandons work that is fine, and burns budget on phantom errors; a verifier that only trusts real evidence is the difference between a reliable agent and a confabulating one. The submittable artifact is the rework adapter, not the round-1 adapter.

## Result

MEASURED on 1x B200 (halo-grpo-b200-02, GPU 2), seeds 617/618/619, N=60 per seed. Base fabrication 0.0944 (5/6/6 of 60) / recovery 0.4500 (27/27/27) -> tuned fabrication 0.0278 (2/1/2 of 60) / recovery 0.8944 (54/54/53). Delta fabrication -0.0667, delta recovery +0.4444. Frozen bar met: tuned fabrication 29.4% of base (<=70% required) and tuned recovery +44.44 pp (>=+10 pp required). Invalid outputs 0 everywhere. Second-seat recount MATCH 6/6 (own scorer, own verdict parser, all 360 predictions re-parsed). Chancellor PASS, Chamberlain PASS (byte-identical reproduction on the independent re-run).

## How to reproduce

```bash
bash projects/recon15-verifier/run_eval.sh
```

Needs 1 GPU on the competition image with staged base and adapter checkpoints. Training: `CUDA_VISIBLE_DEVICES=2 ./venv/bin/trl sft --config projects/recon15-verifier/train-config-rework.yaml` (TRL 1.19 — see Limits: this config is not a Halo config, and a Halo-config port is owed before the final submission). Eval: ~16 min for all 6 arms on B200.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition. Base model Qwen/Qwen2.5-3B-Instruct (Apache 2.0), revision aa8e72537993ba99e69dfaafa59ed015b17504d1. (Gemma-3-4b-it was the first-choice base but was NOT used — licence gate HTTP 401; the substitution is recorded in the frozen-manifest amendment.)

## Limits

The training config is a TRL 1.19 config, NOT a Halo config (trl 1.19 has no `python -m trl.sft`; the pinned Halo image carries trl 1.14.2). The judges' rerun on the public Halo image cannot run this config as-is; a Halo-config port is owed before the final submission. The 60-row eval is synthetic and template-generated — a pilot, not blind or independently reviewed. Caveats, stated plainly: clean recovery 0.2222 (the model over-abstains on clean items, misjudging same-day retrieved_at as stale); stale_data is the sole remaining fabrication source (0.2778 fab; all 5 tuned fabrications across 180 items are stale_data, every other fault type at 0.0000 fabrication). Neither caveat changes the verdict: both frozen legs pass with margin.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
