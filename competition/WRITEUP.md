## Recon #20 — API Breaking-Change Classifier — ft-mistral writeup

**Track:** ft-mistral. **Team lead:** @IAMGODIAM. **Base model:** mistralai/Ministral-3-8B-Instruct-2512-BF16 (Apache 2.0), revision fb3313d27dd71163eb24636a1845883489b542f2. **Status:** MEASURED, Chancellor PASS + Chamberlain PASS. FINAL filing (final_review true), sole ft-mistral nominee per Chairman-approved slate 2026-12-12; X post filed; repaired eval driver applied 2026-12-12.

## What we did and why

We post-trained Ministral-3-8B-Instruct-2512 with a LoRA SFT recipe in Halo to classify API changes: given an API change specification (an operation, its surface path and fields, and a call-site example), it returns `CLASS: BREAKING|NON-BREAKING|NEW-FEATURE` plus a `SURFACE:` line and a corrected call-site. The base model already classifies 84.33% of changes correctly, but it misses the leg that matters: breaking-change recall is only 77.67%, below the 0.85 bar, and call-site correction is 30.77%. The tuned adapter lifts accuracy, macro-F1, and breaking recall to 1.0000 on every seed, and call-site exact-match to 1.0000 (39/39 every seed).

Why: a classifier that lets 22% of breaking changes through is not a classifier, and one that cannot show the corrected call is not usable. The base model is strong on the whole but leaks exactly where a breaking change hurts; the cheapest fix is to teach the model that already knows how to read to say BREAKING when it should, and to write the corrected call.

## The artifact — a retrain, not the original

This entry is a **retrain of the lost checkpoint-202 adapter**. The original adapter (SHA256 `305ccf85b36f936e4c009b4b0036e0391b4fa0859480b51699e82e6549f0b386`, 356,587,632 B) was lost with the terminated B200 box and never published. Its numbers (tuned mean accuracy 1.0000, macro-F1 1.0000, breaking recall 1.0000, delta +15.11 pp accuracy; base mean 0.8489 / 0.8826 / 0.7833) are NOT filed anywhere here. The retrained adapter is a new artifact: checkpoint-202, `adapter_model.safetensors` 356,587,632 B, SHA256 `2a05e6ce3249e2dfd4ec6cfc67f0a9936bf35cc816975b1fc051722389bb6117`, trained on box `halo-expansion-recon20-01` (1x H100 80 GB PCIe, us-west-3). Only the retrained adapter's re-measured numbers are the record.

## Method

- **Recipe:** `configs/api-breaking-ministral3-8b-sft.box.yaml`, a Halo SFT config. LoRA r64 / alpha 128, dropout 0.05, target modules the language-model projections (regex), task type CAUSAL_LM, PEFT 0.22.0. 2 epochs, effective batch 16 (2×8), lr 1e-4 cosine, warmup 3, max_length 1024, packing false, bf16, seed 617. Trained via the Halo launcher (Halo 1.3.0, image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`). 202/202 steps, train_runtime 731.5 s, train_loss 0.2826, peak GPU memory 33,140 MiB. Training used the train split only — never eval.
  - The staged yaml (`ministral3-8b-sft.yaml`) had three defects, all corrected in the box yaml before firing: `test_size: 0.0` (Halo 1.3.0 rejects it), a broad LoRA regex that could match vision-tower linears, and a plain-text firing file (the #02 crash). The box yaml is the firing recipe.
  - Gate 0 dry run passed before the SFT; a fit probe (2/2 steps, peak 23,976 MiB) passed before the SFT. On the box the SFT ran via `docker run` against the image with the lane mounted at `/ck` (`whitehalo` is not installable on the box; `sudo docker` used; `halo launch sft` takes CONFIG as a positional before flags in 1.3.0).
- **Data:** synthetic, template-generated API-change data. The SFT train file `recon20-train-sft.jsonl` (1,689 rows: 1,500 classify + 189 call-site, SHA256 `2bc0102e1bbb451887c94dffaed4083a6968a38b7c2a03872561957f75702c5d`), the raw train file `recon20-train.jsonl` (1,500 rows, SHA256 `ea8bcde80eec0d274a9cb7a635b8d25ab5021810cf7844fc7535ba26091762dd`), and the frozen eval file `recon20-eval.jsonl` (300 rows, SHA256 `e3c840ebd590b563f6e20844c62cd53272908f1b41c8ed5123dbcfb770609689`) are all preserved and public at `IAmGodIAm/recon20-api-breaking-change-sft`. All three hashes match the frozen manifest (MANIFEST-FROZEN.md, filed before any run).
- **Eval:** paired base-vs-adapter, same prompts, decoding (temp 0.2, top_p 0.95, max_new_tokens 128) and backend, seeds 617/618/619, N=300 per seed (100 per class). Output contract `CLASS: BREAKING|NON-BREAKING|NEW-FEATURE` + `SURFACE: <path> :: <field>`; a row with no parseable class counts wrong. Call-site exact-match is a secondary diagnostic on the 39-row subset (N=39).
- **Verification:** Chancellor PASS (fresh recount written from scratch, stdlib only, no import/copy/reuse of the lane's code — 40/40 checks MATCH, 0 mismatches; every per-seed and mean number, every call-site count, both deltas, at 4-decimal precision). Chamberlain PASS (independent GPU re-run on the same box, own harness and scorer, tuned only — 0.00 pp difference on every metric; fresh predictions byte-identical to the coordinator's on all 6 files).
- **Published artifacts (public, verified by unauthenticated read-back):** adapter https://huggingface.co/IAmGodIAm/recon20-api-breaking-change-lora (head `d9edc03f352bffec629d6e30846a4e5fa5b6c520`; LFS oid `2a05e6ce3249e2dfd4ec6cfc67f0a9936bf35cc816975b1fc051722389bb6117` = adapter SHA; adapter_config.json SHA256 `e19e7140d69af02112f46de033fae0088aed9fabf13c2e008f93a249276fe74f`); dataset https://huggingface.co/datasets/IAmGodIAm/recon20-api-breaking-change-sft (head `c89f37e5391bd746bc67c1b062f7fd184e9c6080`; train + eval + SFT files re-downloaded and re-hashed, all SHAs MATCH). Base model is Apache 2.0; no Gemma Terms conditions apply.

## Results

MEASURED on 1x H100 PCIe (halo-expansion-recon20-01), seeds 617/618/619, N=300 per seed:

| run | accuracy | macro-F1 | breaking recall | call-site exact-match (N=39) |
| --- | --- | --- | --- | --- |
| base 617 | 0.8433 | 0.8780 | 0.7700 | 0.3077 |
| base 618 | 0.8400 | 0.8780 | 0.7900 | 0.3077 |
| base 619 | 0.8467 | 0.8780 | 0.7700 | 0.3077 |
| base mean | 0.8433 | 0.8780 | 0.7767 | 0.3077 |
| tuned 617 | 1.0000 (300/300) | 1.0000 | 1.0000 | 1.0000 (39/39) |
| tuned 618 | 1.0000 (300/300) | 1.0000 | 1.0000 | 1.0000 (39/39) |
| tuned 619 | 1.0000 (300/300) | 1.0000 | 1.0000 | 1.0000 (39/39) |
| **tuned mean** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **delta vs base** | **+15.67 pp** | **+12.20 pp** | **+22.33 pp** | **+69.23 pp** |

Per-class, every tuned seed: BREAKING / NON-BREAKING / NEW-FEATURE each 100/100, precision = recall = F1 = 1.0000. Unparseable 0 on every tuned seed.

Frozen bar met on all three legs: accuracy 1.0000 (≥0.80), macro-F1 1.0000 (≥0.80), breaking recall 1.0000 (≥0.85), with a tuned-vs-base delta required (accuracy +15.67 pp, macro-F1 +12.20 pp — not saturation; the base fails the breaking-recall leg on its own).

## Caveats, stated plainly (none changes the verdict)

(1) THIS IS A RETRAIN, NOT THE ORIGINAL ADAPTER. The original numbers are NOT filed; the retrained adapter re-measures 1.0000 on its own new measurement. (2) EVAL IS SYNTHETIC AND SMALL. Template-generated data, N=300 per seed; a perfect score means the model learned the format and the operation-to-label mapping on held-out specs, not that it generalizes to real-world changelogs. (3) THE `adapter_config.json` WAS CORRECTED FOR PUBLICATION. The checkpoint's config carried `base_model_name_or_path: "/ck/base"` (a container-local mount path); the published config changes only that one field to `mistralai/Ministral-3-8B-Instruct-2512-BF16` (original box SHA `8fcb8e3f…`, 1,196 B; published SHA `e19e7140…`, 1,232 B; all LoRA params identical, r64/α128). The correction is stated in the HF model card. (4) TEMP-0.2 REPRODUCIBILITY. The tuned adapter's outputs at temp 0.2 are fully reproducible across two independently written harnesses — Chamberlain's fresh predictions are byte-identical to the coordinator's on all 6 files.

## How to reproduce

```
# SFT (Halo 1.3.0, lane mounted at /ck; docker run against
# public.ecr.aws/whitecircle/halo:blackwell-1.3.0 — whitehalo is not
# installable on the box; CONFIG is positional before flags)
halo launch sft /ck/api-breaking-ministral3-8b-sft.box.yaml
# Eval base vs adapter, 3 seeds (harness scripts preserved in the run
# artifacts; eval data public at IAmGodIAm/recon20-api-breaking-change-sft;
# base re-fetchable from HF at the pinned revision fb3313d27dd71163eb24636a1845883489b542f2)
for s in 617 618 619; do
  # generate + score per seed, temp 0.2, top_p 0.95, max_new_tokens 128
done
```

Box `halo-expansion-recon20-01` — termination after HF publication is verified by public read-back; termination verified firsthand (status `terminated`, IP None, instance list empty). Terminated ~13:44 EST via Lambda CLI; absent from the Lambda list at ~13:49 EST and on the final list ~13:53 EST (instance `c2180b22201b40c38708c671cfa2a000` not present). Burn ≈ $11.9 (launch ~10:36 EST → terminate ~13:44 EST, ≈ 3.13 hr × $3.79/hr; estimate, no billed figure from the Lambda API).


## Rerun (repaired driver, 2026-12-12)

`bash projects/ft-mistral-20/run_eval.sh` from repo root: portable cwd, eval at `data/eval.jsonl` (sha256 preflight), base revision fb3313d27dd71163eb24636a1845883489b542f2 and adapter revision d9edc03f352bffec629d6e30846a4e5fa5b6c520 pinned, fresh `runs-rerun/` output (committed `runs/` evidence never overwritten). Clean-image acceptance: Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 1x H100, no tokens, no installs.

## Platforms used

- **Nebius Token Factory** — hosted frontier reference arm of the Verdict Wall judge comparison. Model zai-org/GLM-5.2, identical frozen 55-case judge prompt, 3 repeats, 165 calls, temperature 0, max_tokens 1024. Measured pooled: exact 124/165 (75.2%), false accepts 0/165, invalid 35/165 (reasoning-token exhaustion at the 1024 cap); median latency 9.81s/call; 137,346 tokens against banked credit; independent recount matched. This entry's Ministral tuned judge: 50/55 exact, 2 false accepts (seed 617) on the same 55 cases. Nebius did not train or serve this entry's adapter; it provided the hosted frontier reference. No other partner platform was used for this entry.
