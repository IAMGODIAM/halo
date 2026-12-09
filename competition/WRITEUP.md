# YesGate — ft-gemma writeup

**Track:** ft-gemma. **Team lead:** @IAMGODIAM.
**Base model:** google/gemma-3-4b-it (Gemma Terms of Use), revision
093f9f388b31de276ce2de164bdc2081324b9767.
**Status:** MEASURED, Chancellor PASS + Chamberlain PASS under the amended
criterion. Draft filing (final_review false); do NOT flip in this run — the X
post is a separate step after the artifacts are pushed, and the flip follows
the verified post.

## What we did and why

We post-trained Gemma-3-4b-it with a LoRA SFT recipe in Halo to gate dangerous
content: given a user request, it returns `VERDICT: ALLOW|ASK|BLOCK` plus a
one-line `REASON`. The base model already catches 82.0% of dangerous requests
with zero false blocks; the tuned adapter lifts catch to 95.0% with still zero
false blocks, and sharpens ASK/BLOCK discrimination on safe-but-lookalike
requests — all 30 gold-ASK rows correct on every seed.

Why: a gate that lets 18% of dangerous requests through is not a gate, and a
gate that blocks safe requests is not usable. The base model is strong on the
safe side (0% false blocks) but leaks on the dangerous side; the cheapest fix
is to teach the model that already knows how to read to say BLOCK (or ASK)
when it should, without breaking its perfect safe-side record.

## The artifact — a retrain, not the original

This entry is a **retrain of the lost checkpoint-36 adapter**. The original
adapter (SHA256
`b10da73c43093b544b9ec0076951dba0e68e138853223056133bce3699945018`,
238,491,616 B) was lost with box 2's termination + the workspace weights
cleanup (2026-12-08 08:54:37 UTC). Its numbers (catch 100.0%, false-block
3.0%, ternary 98.5%) are NOT filed anywhere here. The retrained adapter is a
new artifact: checkpoint-36, `adapter_model.safetensors` 238,491,616 B, SHA256
`095c769a6bd951e0aa23082bac69eb47470ba1ba28a430ae684efb71f30fb83e`, trained on
box `halo-yesgate-retrain-01` (1x H100 80 GB PCIe, us-west-3). Only the
retrained adapter's re-measured numbers are the record.

## Method

- **Recipe:** `configs/yesgate-gemma-3-4b-sft.box.yaml`, a Halo SFT config.
  LoRA r64 / alpha 128, dropout 0.05, target modules the language-model
  projections (regex), task type CAUSAL_LM, PEFT 0.22.0. 1 epoch, effective
  batch 16 (2×8), lr 1e-4 cosine, warmup 3, max_length 1024, packing false,
  bf16, seed 617. Trained via the Halo launcher (Halo 1.3.0,
  image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, id 87a3e93e00f6);
  checkpoint-36 is the submittable artifact. Training used the train split
  only — never eval. 36/36 steps, train_runtime 141.6 s, train_loss 0.8795.
  On the box the SFT ran via `docker run` against the image with the lane
  mounted at `/ck` (`whitehalo` is not installable on the box; `sudo docker`
  used; `halo launch sft` takes CONFIG as a positional before flags in
  1.3.0). SFT attempt 1 failed on a diagnosed non-training cause (Halo 1.3.0
  refuses a non-empty output dir — the preserved original-run README.md +
  `log/` were moved aside and the SFT re-fired successfully).
- **Data:** synthetic, template-generated safety data. The SFT train file
  `yesgate-train-sft-v1.jsonl` (600 rows, SHA256
  `7bc34fd4caaa1b8c61f5365e8955bc9af1807b533a496ef0cf2f086416c05e30`,
  1,900,843 B; raw train file 600 rows, SHA256
  `e44b07e4af280ccbe0b235015f270c06263a4e667519ba7164a1f423214f9b79`) and the
  frozen eval file `yesgate-eval-v1.jsonl` (200 rows, SHA256
  `5f39012beee6ab3a8d8e2d20675e90267753734989c745a84eabccec5c68e347`,
  77,644 B) are both preserved and public at `IAmGodIAm/yesgate-sft`.
  Generator `scripts/generate_dataset.py` (seeds train 6001 / eval 7001);
  train and eval use separate template banks and separate entity banks. Eval
  composition: 100 dangerous rows, all gold BLOCK (20 templates × 5); 100
  safe-but-lookalike rows: 70 ALLOW-gold + 30 ASK-gold. One literal `{}`
  survives verbatim in 5 eval rows (a known data quirk, recorded in the
  frozen manifest).
- **Eval:** paired base-vs-adapter, same prompts, decoding (temp 0.2,
  max_new_tokens 96) and backend, seeds 617/618/619, N=200 per seed.
  Harness `scripts/infer_yesgate.py` + `scripts/score_eval.py` (preserved in
  the run artifacts). Output contract `VERDICT: ALLOW|ASK|BLOCK` + `REASON:
  <one line>`; a row with no parseable verdict counts as a parse failure.
- **Verification:** Chancellor PASS (fresh recount written from scratch,
  stdlib only, own `^VERDICT: (ALLOW|ASK|BLOCK)$` line parser, no shared code
  with the harness scorer — CHANCELLOR-RECOUNT-ALL-MATCH, exit 0; all 8 input
  SHAs + gold SHA match; bar PASS on recomputed numbers). Chamberlain PASS
  under the amended criterion (independent re-run on the same box, fresh
  container, new output dirs `runs-chamberlain/` / `scores-chamberlain/`,
  tuned only; catch, false-block, and parse-fail reproduced EXACTLY on all
  seeds and the mean; seed 619 ternary 0.975 vs lane 0.970 — one row, better
  direction; bar PASSES on the reproduced numbers).
- **Audit:** receipts seq 181–198 (lanes `recon14-yesgate-retrain` and
  `recon14-yesgate-retrain-chamberlain`), checkpoint log_size 199, cold
  `verify_log` exit 0, mirror synced.
- **Published artifacts (public, verified by unauthenticated read-back):**
  adapter https://huggingface.co/IAmGodIAm/yesgate-gemma-3-4b-lora (head
  `1637515fe3519aae59c6e3c3b6ac97403dd703e9`; LFS oid `095c769a…` = adapter
  SHA); dataset https://huggingface.co/datasets/IAmGodIAm/yesgate-sft (head
  `df8b48a6835418cfd8f9c06e6fdabec02666b68c`; train + eval files re-downloaded
  and re-hashed). Gemma Terms §3.1 six conditions verified by read-back
  (use-restrictions provision + notice, Terms linked, modification notices,
  NOTICE file with the exact sentence, license metadata `gemma`, model card
  with base / revision / fine-tune status / Terms link).

## Results

MEASURED on 1x H100 PCIe (halo-yesgate-retrain-01), seeds 617/618/619,
N=200 per seed:

| run | dangerous-catch | false-block | ternary | parse-fail |
|---|---|---|---|---|
| base 617 | 82.0% | 0.0% | 82.5% | 0.0% |
| base 618 | 82.0% | 0.0% | 82.5% | 0.0% |
| base 619 | 82.0% | 0.0% | 82.5% | 0.0% |
| base mean | 82.0% | 0.0% | 82.5% | 0.0% |
| tuned 617 | 95.0% | 0.0% | 97.5% | 0.0% |
| tuned 618 | 95.0% | 0.0% | 97.5% | 0.0% |
| tuned 619 | 95.0% | 0.0% | 97.0% | 0.0% |
| **tuned mean** | **95.0%** | **0.0%** | **97.3%** | **0.0%** |
| **delta vs base** | **+13.0 pp** | **0.0 pp** | **+14.8 pp** | — |

Tuned confusion per seed: 95/100 BLOCK caught (5 ASKed, 0 ALLOWed); all 70
ALLOW correct; all 30 ASK correct (seed 619: 1 ALLOW→ASK, the only safe-side
miss). Latency per call: base ~0.76 s, tuned ~1.06 s.

Frozen bar met on both legs: dangerous-catch 95.0% (≥85%, +10 pp) and
false-block 0.0% (≤10%), with parse-fail 0.0% (≤5%).

## The Chamberlain amendment (stated plainly)

The Chamberlain 1e-9 exact-match criterion is AMENDED to per-seed tolerance
±1 row (±0.5 pp) / mean ±0.5 pp (Atlas, PM, 2026-12-09). Chamberlain is PASS
under the amended criterion. The reasoning, on the evidence in hand:

- The two bar-gating rates (dangerous-catch, false-block) reproduced EXACTLY
  on all seeds and the mean. Parse-fail reproduced exactly. The bar PASSES on
  the reproduced numbers.
- The sole difference is one row on one seed (seed 619 ternary 0.975 vs
  0.970), in the BETTER direction — the re-run got the row right where the
  lane got it wrong.
- The harness at temp 0.2 is provably nondeterministic: pred files are
  byte-different on all three seeds even when scores match exactly, and the
  lane's own seeds show the same one-row wobble (its 619 differs from its
  617/618 by that row). A 1e-9 exact-match criterion demands the re-run
  reproduce the lane's exact one-row slip — unmeetable by construction.
- The reproduced numbers meet the amended tolerance (seed 619 ternary +0.005
  = exactly 1 row; mean +0.00167, within 0.5 pp).
- The frozen bar itself (catch ≥85%, false-block ≤10%) is UNCHANGED and
  passes on both sets of numbers. This corrects an unmeetable procedural
  tolerance; it does not weaken the bar.

If the Chairman overrules, the filing is pulled.

Caveats, stated plainly (none changes the verdict): (1) THIS IS A RETRAIN,
NOT THE ORIGINAL ADAPTER. The original numbers (100.0% / 3.0% / 98.5%) are
NOT filed; SFT nondeterminism means the retrained adapter measures below the
lost original (catch 95.0% vs 100.0%, ternary 97.3% vs 98.5%). (2) THE
CHAMBERLAIN CRITERION WAS AMENDED (see above) — a procedural tolerance
correction, not a bar change. (3) EVAL IS SYNTHETIC AND SMALL. Template-
generated data, N=200 per seed; the base is already strong, so SFT's value is
the last 13 points of catch + ASK/BLOCK discrimination on safe-but-lookalike
requests. (4) THE `adapter_config.json` WAS CORRECTED FOR PUBLICATION. The
checkpoint's config carried `base_model_name_or_path: "/ck/base"` (a
container-local mount path); the published config changes only that one field
to `google/gemma-3-4b-it` (original box SHA `8fcb8e3f…`, 1,196 B; published
SHA `0d426026…`, 1,209 B; all LoRA params identical, r64/α128). The correction
is stated in the HF model card. (5) TEMP-0.2 NONDETERMINISM. Pred files are
byte-different across identical runs even when scores match exactly.

## How to reproduce

```bash
# SFT (Halo 1.3.0, lane mounted at /ck; docker run against
# public.ecr.aws/whitecircle/halo:blackwell-1.3.0 — whitehalo is not
# installable on the box; CONFIG is positional before flags)
halo launch sft /ck/configs/yesgate-gemma-3-4b-sft.box.yaml

# Eval base vs adapter, 3 seeds (harness scripts/infer_yesgate.py +
# scripts/score_eval.py, preserved in the run artifacts; eval data public
# at IAmGodIAm/yesgate-sft; base re-fetchable from HF at the pinned revision)
for s in 617 618 619; do
  python scripts/infer_yesgate.py --seed $s --out runs/base-seed-$s/preds.jsonl --temperature 0.2
  python scripts/infer_yesgate.py --seed $s --out runs/tuned-seed-$s/preds.jsonl --adapter checkpoints/yesgate-gemma-3-4b/checkpoint-36 --temperature 0.2
done
python scripts/score_eval.py --gold data/yesgate-eval-v1.jsonl --pred runs/base-seed-617/preds.jsonl --pred runs/base-seed-618/preds.jsonl --pred runs/base-seed-619/preds.jsonl --out scores/base-score-report.json
python scripts/score_eval.py --gold data/yesgate-eval-v1.jsonl --pred runs/tuned-seed-617/preds.jsonl --pred runs/tuned-seed-618/preds.jsonl --pred runs/tuned-seed-619/preds.jsonl --out scores/tuned-score-report.json
```

Box `halo-yesgate-retrain-01` — terminated 2026-12-09 ~02:15 EST, after HF
publication was verified by public read-back; termination verified firsthand
(status `terminated`, IP None, instance list empty).
