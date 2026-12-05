# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: work

## What changed and why

We added a new project, projects/chancellor, that post-trains Muse Glimmer 30B with a LoRA SFT recipe (glimmer-sft.yaml) to act as an independent review judge over workflow evidence. The training data is synthetic and template-generated (600 train / 40 dev items across five verdict families), produced by projects/chancellor/dataset.py. A paired evaluator (infer.py + bench.py) scores the base model and the adapter on 15 hand-authored eval cases across three fixed seeds, counting exact verdict-and-reason matches, false accepts, and missed accepts. The judge is advisory only: it cannot approve, sign, publish, spend, or execute, and an approval gate and state verifier remain outside the model. A trained model is only worth shipping if it beats the prompted base on unfamiliar phrasing without increasing false acceptance.

## Result

Not yet measured. No GPU training or model inference run has occurred yet, and the manifest holds no numbers - by design, result fields are filled only from measured runs.

## How to reproduce

```bash
bash projects/chancellor/run_eval.sh
```

Needs 1 GPU on the competition image with staged base and adapter checkpoints (BASE_DIR / ADAPTER_DIR). GPU type and minutes are recorded here once measured.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition - the Muse Glimmer LoRA SFT example was adapted for the recipe.

## Limits

The 15-case eval is hand-authored and synthetic - a pilot, not blind or independently reviewed. Train and dev share generator templates, so neither estimates generalization; a frozen, independently authored holdout is required before any generalization claim. The GPU inference path is untested. Verdicts are advisory labels only and authorize nothing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
