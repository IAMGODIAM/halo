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
- Branch of the public fork that holds the final code: ft-gemma-weedid

## What changed and why

We added a new project, projects/weedid, that post-trains Gemma-3-4b-it with a LoRA SFT recipe (weedid-sft-seed617.yaml) to identify invasive weed species from field photographs: given one image, it returns one of nine species names (Chinee apple, Lantana, Parkinsonia, Parthenium, Prickly acacia, Rubber vine, Siam weed, Snake weed, or Negative). The SFT train file (`weedid-sft-train.parquet`, 14,002 rows) is NOT preserved — it was built on box 2 and is gone with that box's termination; the dataset repo `IAmGodIAm/weedid-sft` publishes the frozen eval split only (`eval.parquet`), with the gap stated plainly; scoring is a paired base-vs-adapter evaluation on a frozen 3,507-row eval split across three fixed seeds, measuring top-1 accuracy. The base model is nearly blind on this task (9.55% top-1, never once Parkinsonia or Snake weed, almost never Negative); the tuned model fixes all three. The submittable artifacts are the three checkpoint-832 adapters (seeds 617, 618, 619), not any other checkpoint.

## Result

MEASURED on 1x B200 (halo-grpo-b200-01, GPU 7), seeds 617/618/619, N=3,507 per seed. Base top-1 accuracy 0.0955 (335/3,507). Tuned: seed 617 0.9145 (3,207/3,507), seed 618 0.9139 (3,205/3,507), seed 619 0.9147 (3,208/3,507); mean 0.9144; delta vs measured base +81.88 pp. Frozen bar met with margin on both legs: mean tuned accuracy >= 0.80 (0.9144, +11.44 pp), delta >= 10 pp (+81.88 pp, +71.88 pp). Chancellor PASS, Chamberlain PASS (independent re-run 2026-12-08 18:27–18:58 UTC; tuned numbers identical to the eval lane on every scored number; score JSONs scored-identical).

## How to reproduce

```bash
bash projects/weedid/weedid-eval-run.sh
```

Needs 1 GPU on the competition image; the driver resolves the repo root, fetches the pinned base model, adapters and eval split from Hugging Face, verifies their SHA256s, and fails nonzero on any error. Eval: base 1,521 s; tuned 571–625 s per seed on B200. Training: Halo 1.3.0 SFT via `weedid-sft-seed617.yaml` (ran on box 2; no training log survives — see Limits).

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition. Base model google/gemma-3-4b-it (Gemma Terms of Use), revision 093f9f388b31de276ce2de164bdc2081324b9767. Eval data: frozen 3,507-row split (eval.parquet, SHA256 ce6903c4a3a0e289008161a8e2aa2f3d26bea8a0876c4abad98eae6163e78d4d).

## Limits

Caveats, stated plainly (none changes the verdict): (1) THE `adapter_config.json` IS RECONSTRUCTED, NOT BYTE-IDENTICAL TO THE ORIGINAL. The box-2 preservation copied only the three `adapter_model.safetensors` files to box 1; the originals are gone with box 2's termination. The config was rebuilt from the frozen SFT recipe with PEFT 0.22.0 (SHA256 49e62e3e32ef541a804518ef7769f43b43ce94d869ba8dbbeafc164bd9c10cf6; original recorded SHA be4c84837dd73d7dc4a4056c652aee33692ad47f1fc936970f419a8f51b2e512). Functional correctness is confirmed by the eval and the independent Chamberlain re-run. (2) THE SFT RECEIPT IS RETROSPECTIVE. SFT ran on box 2; no training log survives on box 1. The adapters' weights are SHA-verified; the training itself is not re-verified. (3) SECONDARY METRIC NOT MEASURED. Weed-vs-crop binary accuracy on Plant Seedlings (N=795) was not measured; the frozen bar does not depend on it. (4) SFT TRAIN FILE NOT PRESERVED. The train file (`weedid-sft-train.parquet`, 14,002 rows, recorded SHA256 `58aacc147ffb649b98215e50402f332d5120922c03712e06a6cea6132dcd365b`) was built on box 2 and is gone with that box's termination; no copy was located on box 1 or in the workspace. The dataset repo `IAmGodIAm/weedid-sft` publishes the frozen eval split only, with the gap stated plainly. Chinee apple is the weakest tuned class (~0.795), mostly confused with Negative.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
