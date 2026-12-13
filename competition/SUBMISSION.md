# Submission

## Track
- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: ft-gpt-oss

## What changed and why
We added projects/ft-gpt-oss, which post-trains gpt-oss-20b with a Halo LoRA SFT recipe (attention-only r16/alpha32, 2 epochs, lr 1e-4) to classify agent trajectory steps into exactly one of six house failure modes: CLEAN, Shortcut Spiral, Confidence Mirage, Phantom Verification, Tunnel Vision, Deferred Debt. Training data is synthetic (600 train, 100/class, public dataset IAmGodIAm/ft-gpt-oss-failure-mode-sft). A paired evaluator scores base vs adapter on 240 eval cases (40/class) across three seeds. The base reasons well but does not know the house taxonomy boundaries; the adapter speaks it exactly.

## Result
Measured 2026-12-13 on 1x H100 80GB (Lambda credits), paired base vs adapter, temp 0.2, seeds 617-619, N=240/seed, matching submission.yaml:
- Macro-F1 tuned **1.0000** (1.0000 each seed) vs base **0.7889** (0.7951/0.8045/0.7671). Delta +21.11pp. Parse-fail 0 both arms.
- Frozen quality gate (filed before any run): tuned >= 0.85 AND >= base + 10pp AND parse-fail <= 5%. PASS all legs.
- Chancellor independent recount ALL-MATCH; Chamberlain fresh-container GPU re-run tuned macro-F1 1.0000.

## How to reproduce
```bash
bash projects/ft-gpt-oss/run_eval.sh
```
1 GPU, Halo competition image, public base + adapter (IAmGodIAm/ft-gpt-oss-failure-mode-lora), no tokens, ~10 minutes.

## What it builds on
Halo competition branch; alt2 failure-mode dataset/recipe reused from our ft-gemma alternate work. Adapter and dataset public on Hugging Face; writeup https://huggingface.co/spaces/IAmGodIAm/ft-gpt-oss-writeup

## Limitations
Synthetic templated eval, same generator family as train; perfect score measures taxonomy/template fit, not real-trajectory generalization. One training seed, eval repeated three seeds.
