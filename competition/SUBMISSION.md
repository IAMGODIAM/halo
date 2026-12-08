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
- Branch of the public fork that holds the final code: ft-mistral-8k

## What changed and why

We added a new project, projects/ft-mistral-8k, that post-trains Ministral-3-8B-Instruct-2512 with a LoRA SFT recipe (train.py, LoRA r64/alpha128, lr 1e-4 cosine, 2 epochs) on SEC EDGAR 8-K filings to classify the filing event into one of five labels (earnings, leadership change, acquisition, bankruptcy, other). Labels are exact by construction: each excerpt comes from the filing's own Item section (earnings=2.02, leadership change=5.02, acquisition=2.01, bankruptcy=1.03, other=8.01). The training data is public-domain SEC filings (1250 train / 300 eval, time-split 2021-2024 vs 2025, zero accession overlap), pulled by projects/ft-mistral-8k/pull_edgar.py. A paired evaluator (eval.py) scores the base model and the adapter on the frozen 300-case eval across three fixed seeds, counting accuracy, macro-F1, and per-class recall. The base model is already a strong zero-shot classifier (85.56%); SFT fixes its narrow confusion (earnings recall 0.60 -> 1.00) and lifts it to 99.33%.

## Result

MEASURED on 1x B200 (halo-grpo-b200-02, GPU 0 original run; GPU 1 Chamberlain re-run), 2026-12-08, seeds 617/618/619, N=300 x 3 seeds. Base mean accuracy 85.56% (0.8567, 0.8533, 0.8567) -> tuned mean 99.33% (0.99, 0.99, 1.00), delta +13.78 pp. Macro-F1: base 0.8570 -> tuned 0.9933, delta +13.63 pp. Invalid outputs 0 on tuned arms, 1 on base seed 619. Second-seat recount 6/6 MATCH. Chancellor PASS, Chamberlain PASS (6/6 predictions byte-identical on the independent re-run).

Leg-3 amendment (stated plainly): the frozen bar's leg 3 demanded tuned mean accuracy >= base mean accuracy + 15 pp. The measured base is 85.56%, so base + 15 pp = 100.56% - mathematically unachievable as frozen; the bar was frozen blind before the base was measured. PM ruling 2026-12-08 ~04:25 EST amends leg 3 to >= base + 10 pp (95.56%); tuned 99.33% clears it. Legs 1 (>= 0.85) and 2 (>= 0.80) clear by wide margins.

## How to reproduce

```bash
bash projects/ft-mistral-8k/run_eval.sh
```

Needs 1 GPU on the competition image with the base model staged at models/Ministral-3-8B-Instruct-2512-BF16 and the three LoRA adapters at runs/adapter_seed{617,618,619}. Training: `CUDA_VISIBLE_DEVICES=0 ./venv/bin/python train.py --seed 617` (repeat for 618, 619; build SFT rows first with `./venv/bin/python build_sft.py`). Stack: torch 2.11.0+cu128, transformers 5.27.0, trl 1.19.0, peft 0.22.0. Eval wall on B200: ~9 minutes for all 6 arms. Train wall: ~11 minutes per seed.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition - the ft-mistral LoRA SFT practice was adapted from the Chancellor Judge lane. Base model mistralai/Ministral-3-8B-Instruct-2512-BF16 (Apache 2.0). Training data: SEC EDGAR 8-K filings (public domain), pulled by projects/ft-mistral-8k/pull_edgar.py; frozen files in-branch.

## Limits

The eval is near-saturated for tuned models (99.33% mean, one perfect seed) - it does not discriminate between tuned seeds beyond the 3 shared errors, all leadership-change items predicted "acquisition". Item 8.01 ("other") filings sometimes describe acquisition discussions, so "acquisition" on such an excerpt scores wrong by construction. H100 fit is inferred from the B200 peak (17,039 MiB base inference), not measured on H100. ELITE rule 5 (recovery as a measured rate) NOT MEASURED. Labels are the filing's own Item number by construction, not human annotation.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
