# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: nebius
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

We added a new project, projects/chancellor, that post-trains Muse Glimmer 30B with a LoRA SFT recipe (glimmer-sft.yaml) to act as an independent review judge over workflow evidence. The training data is synthetic and template-generated (600 train / 40 dev items generated across five verdict families; the trained epoch used the frozen 570 train / 30 eval split stated in submission.yaml), produced by projects/chancellor/dataset.py. A paired evaluator (infer.py + bench.py) scores the base model and the adapter on 15 hand-authored eval cases across three fixed seeds, counting exact verdict-and-reason matches, false accepts, and missed accepts. The judge is advisory only: it cannot approve, sign, publish, spend, or execute, and an approval gate and state verifier remain outside the model. A trained model is only worth shipping if it beats the prompted base on unfamiliar phrasing without increasing false acceptance.

## Result

Headline measured 2026-12-12 on the clean competition image, 1x H100 PCIe 80 GB (Lambda), paired base vs adapter, seeds 617-619 (bench), matching submission.yaml:

- Bench (15 hand-authored cases, seeds 617-619, Dec 12 clean-image): tuned **12.00/15** vs base **9.33/15** (base 9/9/10 per seed, tuned 12/12/12). Delta +2.67/15 (+17.78 pp). Zero invalid outputs and zero false accepts on the tuned arm.
- Prior leg, measured 2026-12-10 on the host stack (retained for provenance, not the headline): bench tuned 12.33/15 vs base 8.67/15 (base 9/8/9, tuned 12/12/13 per seed), delta +3.67/15. Per-seed Wilson 95% intervals for that Dec 10 leg are in the writeup; its bench delta is positive at 95% only when the 3 seeds are pooled (Newcombe [+5.49, +41.22] pp, pooled across seeds).
- Holdout (40 frozen cases, 5 seeds, Dec 10 prior leg): tuned **35.6/40** vs base **28.6/40**, delta +7.0/40 (+17.50 pp), Newcombe 95% [+9.78, +25.04] pp (pooled across seeds).
- Full 55 (5 seeds, Dec 10 prior leg): tuned **48.2/55** vs base **37.8/55**, delta +10.4/55 (+18.91 pp), Newcombe 95% [+12.09, +25.54] pp (pooled across seeds).
- False accepts **0** both arms, all seeds (Dec 10 leg). Tuned invalid 0; base invalid 83 total across 5 seeds (Dec 10 leg).
- Overlap: 0 exact matches between the 55 eval cases and the 600 generated train rows; max token-set Jaccard 0.222 (word-token tokenization; 0.105 whitespace-split); 0 near-duplicates.
- In the Dec 10 prior leg, the tuned arm reproduces the Dec 7 run exactly, per id, on all 5 seeds (0 diffs). The base arm diverges from Dec 7 (9/11/8/13/11 per-id diffs, all invalid/parseable flips) — the base model at temperature 0.2 is nondeterministic in whether it emits parseable JSON at all. See the writeup.

## How to reproduce

```bash
bash projects/chancellor/run_eval.sh
```

Needs 1 GPU on the competition image with staged base and adapter checkpoints (BASE_DIR / ADAPTER_DIR). GPU type H100; the command takes ~16 minutes (Dec 12 clean-image measured wall, matching submission.yaml run.minutes; the Dec 10 host-stack prior leg took 44m14s for 6 legs, seeds 617-619 x base+tuned).

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition - the Muse Glimmer LoRA SFT example was adapted for the recipe.

## Limits

The 15-case eval is hand-authored and synthetic — a pilot, not blind or independently reviewed. Train and dev share generator templates, so neither estimates generalization; the frozen, independently authored 40-case holdout (frozen 2026-12-06, before training) is the generalization check, and it is reported above. The epoch ran on the host stack rather than the whitehalo launcher: the training box's NVIDIA driver (570.148.08) sits below the Halo image's CUDA 13.2 floor (R580+) and the container socket was not usable there. Verdicts are advisory labels only and authorize nothing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
