# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

We added a new project, projects/ft-mistral-judge, that post-trains Ministral-3-8B-Instruct-2512 with a LoRA SFT recipe (ministral3-8b-sft.yaml, ported from the frozen ft-meta Chancellor recipe) to act as an independent review judge over workflow evidence. The training data is synthetic and template-generated (600 train / 40 dev items across five verdict families), produced by projects/ft-mistral-judge/dataset.py. A paired evaluator (infer_ministral.py + bench.py) scores the base model and the adapter on a 15-case hand-authored bench and a frozen 40-case holdout across three fixed seeds, counting exact verdict-and-reason matches, false accepts, and missed accepts. The judge is advisory only: it cannot approve, sign, publish, spend, or execute, and an approval gate and state verifier remain outside the model. A trained model is only worth shipping if it beats the prompted base on unfamiliar phrasing without increasing false acceptance. This entry tests whether the Chancellor 5-verdict synthetic policy transfers across model families (Glimmer 30B -> Ministral 3 8B).

## Result

MEASURED on 1x B200 (halo-grpo-b200-01, GPU 1), 2026-12-07, seeds 617/618/619, N=15 x 3 seeds (bench) and N=40 x 3 seeds (holdout). Bench: base mean 7.67/15 (7, 8, 8) -> tuned mean 13.00/15 (13, 13, 13), delta +5.33/15 (+35.6 pp). Holdout: base mean 16.00/40 (15, 16, 17) -> tuned mean 37.00/40 (37, 37, 37), delta +21.00/40. False accepts 0 on both arms (bench); invalid outputs 0 everywhere. Second-seat recount 12/12 MATCH. Chancellor PASS, Chamberlain PASS (12/12 predictions byte-identical on the independent re-run).

## How to reproduce

```bash
bash projects/ft-mistral-judge/run_eval.sh
```

Needs 1 GPU on the competition image with staged base and adapter checkpoints (BASE_DIR / ADAPTER_DIR). Training: `whitehalo launch sft projects/ft-mistral-judge/ministral3-8b-sft.yaml --gpus 1` (Halo 1.3.0; 36/36 steps, 91.74 s, train_loss 0.4005). Eval walls on B200: bench base 24-26 s, tuned 30-34 s per run; holdout base 37-38 s, tuned 49-50 s.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition - the Chancellor Glimmer LoRA SFT example was adapted for the recipe. Base model mistralai/Ministral-3-8B-Instruct-2512-BF16 (Apache 2.0). Training dataset IAmGodIAm/chancellor-judge-sft (public, revision cb834192cef40c93323c8912ae7831041c61b1ee).

## Limits

The 15-case eval is hand-authored and synthetic - a pilot, not blind or independently reviewed. Train and dev share generator templates, so neither estimates generalization; the frozen 40-case holdout is the robustness read. The staged workspace fetch_data.sh is still the broken version - the fixed curl fetch must be the one placed in-branch. H100 fit is inferred from the B200 peak (24,917 MiB), not measured on H100. ELITE rule 5 (recovery as a measured rate) NOT MEASURED. Verdicts are advisory labels only and authorize nothing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
