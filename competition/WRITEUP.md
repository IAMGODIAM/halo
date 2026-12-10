## alt6 Harden — Production-Readiness Auditor — ft-mistral writeup

**Track:** ft-mistral. **Team lead:** @IAMGODIAM. **Base model:** mistralai/Ministral-3-8B-Instruct-2512-BF16 (Apache 2.0), revision fb3313d27dd71163eb24636a1845883489b542f2. **Status:** MEASURED, Chancellor PASS + Chamberlain PASS. Draft filing (final_review false); do NOT flip in this run — the X post is a separate step after the artifacts are pushed, and the flip follows the verified post.

## What we did and why

We post-trained Ministral-3-8B-Instruct-2512 with a LoRA SFT recipe in Halo to audit code for production readiness: given a code sample, the model returns the exact subset of the 4-item checklist (`authz, indexes, rate_limit, monitoring`) that the sample is missing. The base model already gets 0.2500 exact-match, but 35/80 of its outputs are unparseable — it pads with `none` tokens (`authz,none,none,none`) instead of emitting a clean checklist set. The tuned adapter lifts exact-match to 1.0000 on every seed with 0 invalid outputs and mean per-item F1 1.0000.

Why: an auditor that cannot emit a parseable answer 44% of the time is not an auditor, even when its per-item signal is decent (base mean per-item F1 0.7093). The cheapest fix is to teach the model that already knows how to read code to say exactly which checklist items are missing, in canonical order, every time.

## The artifact — a retrain, not the original

This entry is a **retrain of the lost Dec 8 adapter**. The original adapter was lost with the terminated B200 boxes and never published. Its numbers are NOT filed anywhere here. The retrained adapter is a new artifact: seed 617, checkpoint-19, `adapter_model.safetensors` 89,199,976 B, SHA256 `ede1d832e795b745a04580a7a1b9ebb7f4edbafd2e98d5f92a108547788da243`, trained on box `halo-expansion-alt6-01` (1x H100 80 GB PCIe, us-west-3). Only the retrained adapter's re-measured numbers are the record. The retrain reproduced Dec 8 bit-for-bit: all four new prediction files and all four new results JSONs hash-match Dec 8 exactly. The three tuned prediction files are byte-identical across seeds (SHA256 `5a99ef3c...`), so the seed adapters are functionally identical on the frozen eval — seed 617 is the filing checkpoint.

## Method

- **Recipe:** `harden-sft-617.yaml`, a Halo SFT config. LoRA r16 / alpha 32, dropout 0.05, target modules the language-model projections (regex), task type CAUSAL_LM, PEFT 0.22.0. 1 epoch, effective batch 16 (2x8), lr 2e-4 cosine, warmup 1 step, max_length 1024, packing false, `assistant_message_template: "[/INST]"`, `test_size: 0.05` (304 train examples, 19 steps/seed). Trained via the Halo launcher (Halo 1.3.0, image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`). 19/19 steps per seed, ~64 s per seed. Training used the train split only — never eval.
  - The frozen `train.jsonl` rows are plain `{"code","label","missing"}` — Halo's `conversation_field: prompt` iterates the string and crashes (the #02 shape). The retrain fired `train-conv.jsonl` (conversational shape, instruction byte-identical to `eval.py`); the frozen file stays untouched.
  - One first-attempt failure, root-caused and fixed desk-side: the base-model snapshot fetched with `hf download --include` held only 15/18 files, and Halo's offline resolver refused the incomplete snapshot. An online `snapshot_download` completed it to 18/18 and the re-run passed. No revision change, no substitute.
- **Data:** template-generated code-audit data. The SFT train file `train-conv.jsonl` (320 rows, SHA256 `69fb8abe3239522e0f8ac0b137a0011fa454a2e6d4af5026f38e094044c27163`), the raw train file `train.jsonl` (320 rows, SHA256 `5e1042baf776b63f0a9bc17268a562a11e9b5c540706fe4bec02372af1041a06`), and the frozen eval file `eval.jsonl` (80 rows, SHA256 `add50c8deb2f23285c3007350473144e4082247f5ab81b86ad0148d303ecc8f9`) are all preserved and public at `IAmGodIAm/alt6-harden-sft`. All three hashes match the frozen manifest (MANIFEST-FROZEN.md, filed before any run). The dataset generator (`build_alternates.py`) is NOT in the surviving mirror — the frozen data files survive hash-verified, but the generator cannot be re-run from this repo alone.
- **Eval:** paired base-vs-adapter, same prompts, greedy decoding (temperature 0), same backend, seeds 617/618/619, N=80 per seed (16 label sets x 5 rows). Output contract: the exact checklist subset in canonical order (`authz, indexes, rate_limit, monitoring`), or `none` for the empty set; a row with no parseable checklist counts invalid and NOT an exact match.
- **Verification:** Chancellor PASS (fresh recount written from scratch, no import/copy of the lane's `score.py` — tuned 1.0000 on all 3 seeds; caught both planted summary errors, the seed-618 cell and the headline delta, and recorded the strict-parse base 0.1875). Chamberlain PASS (independent GPU re-run on the same box, own harness and scorer, tuned only — 1.0000 on every seed, within +/-3 pp; fresh predictions byte-identical to the coordinator's on all 3 tuned files). Second-seat recount: ALL-MATCH.
- **Published artifacts (public, verified by unauthenticated read-back):** adapter https://huggingface.co/IAmGodIAm/alt6-harden-mistral-3-8b-lora (head `98f81a05ebac689fd76d3886febfea639601ded2`; LFS oid `ede1d832e795b745a04580a7a1b9ebb7f4edbafd2e98d5f92a108547788da243` = adapter SHA; adapter_config.json SHA256 `0e6b9c2ba1a5e1d4129d16a9b993e3133cf9908344fb6d946a13a59c789d9eb8`); dataset https://huggingface.co/datasets/IAmGodIAm/alt6-harden-sft (head `3d663167fbc61bc5b9b70f3896b07dbd60f64b64`; train + train-conv + eval + README re-downloaded and re-hashed, all SHAs MATCH). Base model is Apache 2.0; no Gemma Terms conditions apply. The adapter config was NOT corrected for publication — it ships as trained.

## Results

MEASURED on 1x H100 PCIe (halo-expansion-alt6-01), seeds 617/618/619, N=80 per seed:

| run | exact-match | 95% CI | invalid | mean per-item F1 |
| --- | --- | --- | --- | --- |
| base 617 | 0.2500 (20/80) | Wilson [0.1681, 0.3548] | 35 | 0.7093 |
| base 618 | 0.2500 (20/80) | Wilson [0.1681, 0.3548] | 35 | 0.7093 |
| base 619 | 0.2500 (20/80) | Wilson [0.1681, 0.3548] | 35 | 0.7093 |
| base mean | 0.2500 | Wilson [0.1681, 0.3548] | 35 | 0.7093 |
| tuned 617 | 1.0000 (80/80) | Wilson [0.9542, 1.0000] | 0 | 1.0000 |
| tuned 618 | 1.0000 (80/80) | Wilson [0.9542, 1.0000] | 0 | 1.0000 |
| tuned 619 | 1.0000 (80/80) | Wilson [0.9542, 1.0000] | 0 | 1.0000 |
| **tuned mean** | **1.0000** | **Wilson [0.9542, 1.0000] per seed; pooled 240/240 [0.9842, 1.0000] (repeat-stability view, not independent evidence)** | **0** | **1.0000** |
| **delta vs base** | **+75.00 pp** | **paired bootstrap [+65.00, +83.75] pp; pooled paired bootstrap [+69.58, +80.42] pp** | **−35** | **+0.2907** |

Frozen bar met on both legs: tuned exact-match 1.0000 (≥ 0.70), delta +75.00 pp above the measured base (≥ 15 pp). N=80/seed, 3 seeds (617/618/619), greedy decoding (temperature 0). Base per-item F1: authz 0.7059 / indexes 0.4286 / rate_limit 0.9333 / monitoring 0.7692. Tuned per-item F1: 1.0 on all four items, all three seeds (40 TP each, 0 FP, 0 FN).

### SFT losses (verified against `trainer_state.json` on the box — local copies hash-match the box files exactly)

| Seed | Steps | First loss | Last loss | Mean loss | Final mean token acc. |
|---|---|---|---|---|---|
| 617 | 19 | 3.1230 | 1.0505 | 1.3995 | 0.9406 |
| 618 | 19 | 3.5063 | 0.9513 | 1.4182 | 0.8661 |
| 619 | 19 | 3.4966 | 1.0226 | 1.4029 | 0.8654 |

Peak GPU memory 25,194 MiB (~56 GB headroom on the 80 GB H100; no B200 needed).

### Sensitivity check — strict parse of the base arm (disclosed, not hidden)

The filed numbers use the lane rule: any prediction containing `none` counts as an empty-set prediction, giving base 20/80 and delta +75.00 pp. Under the strict reading of the metric definition, the 5 mixed-`none` rows are unparseable and NOT exact matches — eval-0001/0028/0035/0067/0077 (gold `[]`, prediction containing a label + nones) — giving base **0.1875 (15/80)**, Wilson 95% **[0.1171, 0.2866]**, and delta **+81.25 pp**, paired bootstrap 95% **[+72.50, +90.00] pp**. The bar passes under either parse by a wide margin, and the filed +75.00 pp is the more conservative delta. The strict-parse per-item base F1s are authz 0.8000 / indexes 0.6000 / rate_limit 1.0000 / monitoring 1.0000 (mean 0.8500); tuned F1s are 1.0000 under either rule.

## Uncertainty, overlap, and provenance — Eval Scale Standard filing gate

- **N per seed: N=80/seed, 3 seeds (617/618/619), greedy decoding (temperature 0).** Every headline number below carries its 95% interval, computed by the named method (Wilson for rates, paired bootstrap for the delta) and consistent with the raw outputs.
- **Tuned exact-match 1.0000 (80/80 per seed): Wilson 95% [0.9542, 1.0000] per seed.** Pooled 240/240: [0.9842, 1.0000] — labeled pooled as the repeat-stability view, not independent evidence.
- **Base exact-match, lane rule 0.2500 (20/80): Wilson 95% [0.1681, 0.3548].**
- **Delta, lane rule +75.00 pp: paired bootstrap 95% CI [+65.00, +83.75] pp.** Pooled paired bootstrap: [+69.58, +80.42] pp.
- **Strict-parse sensitivity: base 0.1875 (15/80), Wilson [0.1171, 0.2866]; delta +81.25 pp, paired bootstrap [+72.50, +90.00] pp.**
- **Reading:** the PASS is robust — the delta CI lower bound (+65 pp) is more than four times the 15 pp bar. But "1.0000" on 80 items means the true rate is plausibly 95.4% or better, not literally 100%.
- **Overlap result: 80/80 eval rows verbatim in train.** Every eval row appears verbatim in train — 16 unique code samples, 5 copies each in eval, 20 copies each in train. This is exactly why the memorization caveat stays.
- **Disclosure:** Synthetic, generator build_alternates.py (NOT in the surviving mirror — provenance gap; any future scaling works from the frozen data files), N=80/seed, overlap 80/80 eval rows verbatim in train, 16 templates.
- **Diversity: 16 templates, below the 20 minimum.** alt6 files at Tier 2 on N (80/seed) and fails Tier 2 on diversity. That is exactly why the memorization caveat (16 templates, zero held-out samples — the PASS certifies the frozen bar, not generalization) stays in the writeup.

## Caveats, stated plainly (none changes the verdict)

(1) **MEMORIZATION, NOT GENERALIZATION.** 16 templates, zero held-out samples. The frozen eval reuses the same 16 deterministic code samples as the training set — every eval row appears verbatim in train (20x each). Overlap: 80/80 eval rows verbatim in train. This PASS certifies the frozen bar (tuned 1.0000 vs measured base 0.2500, +75 pp), NOT generalization to unseen code. If the entry is to mean anything beyond the frozen bar, the eval needs held-out code samples the model never trained on. (2) THIS IS A RETRAIN, NOT THE ORIGINAL ADAPTER. The original numbers are NOT filed; the retrained adapter re-measures 1.0000 on its own new measurement, reproducing Dec 8 bit-for-bit. (3) THE DATASET GENERATOR IS ABSENT from the surviving mirror — the frozen data files survive hash-verified, but the generator cannot be re-run from this repo alone. (4) CONTENT CHECKED FIRSTHAND: tuned predictions are clean checklist sets in canonical order, never garbage, never empty except `none` where gold is empty; 16 distinct prediction strings per tuned file; the 8 sample rows (eval-0001/0009/0017/0025/0041/0057/0073/0080) match gold exactly on all three seeds.

## How to reproduce

```
# SFT (Halo 1.3.0, lane mounted at /ck; docker run against
# public.ecr.aws/whitecircle/halo:blackwell-1.3.0 — whitehalo is not
# installable on a fresh box; CONFIG is positional before flags)
halo launch sft /ck/harden-sft-617.yaml
# Eval base vs adapter, 3 seeds (harness scripts preserved in the repo;
# eval data public at IAmGodIAm/alt6-harden-sft; base re-fetchable from HF
# at the pinned revision fb3313d27dd71163eb24636a1845883489b542f2)
bash projects/ft-mistral-alt6/run_eval.sh
```

1x H100 PCIe, Ministral-3-8B-Instruct-2512-BF16, ~5 minutes for the eval command.
