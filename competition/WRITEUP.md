## LogSqueezer — failure-preserving log compression — ft-gemma writeup

**Track:** ft-gemma. **Team lead:** @IAMGODIAM. **Base model:** google/gemma-3-4b-it (Gemma Terms of Use), revision 093f9f388b31de276ce2de164bdc2081324b9767. **Status:** MEASURED, Chancellor PASS + Chamberlain PASS. Draft filing (final_review false); do NOT flip in this run — the X post is a separate step after the artifacts are pushed, and the flip follows the verified post.

## What we did and why

Agent tool output is verbose. The naive fix — truncate or summarize — drops exactly the lines the agent needs next: failure lines, error codes, stack-trace heads, anomalous lines. Pithio's maker flagged this failure mode: "what happens when the information being removed is the exact information the agent needs?" LogSqueezer compresses the log while preserving every failure line verbatim, and accounts for everything it removes in a manifest with exact counts and recovery keys.

We post-trained Gemma-3-4B-IT with a LoRA SFT recipe in Halo on 300 synthetic, template-generated log-compression rows (100 pytest + 100 build + 100 JSON/terminal). Each training row is a conversation: the pinned instruction paragraph (377 chars) as system, `RAW OUTPUT:\n<raw log>` as user, the gold compressed output verbatim as assistant (`COMPRESSED:\n<compressed log>\nMANIFEST:\n<manifest JSON>`). The model learns to fold only provably redundant repetition (with exact counts) and never to fold, truncate, or paraphrase a failure line. The base model drops 92% of failure lines (preservation 0.0766); the tuned adapter preserves 1.0000 (783/783 across 3 seeds) at a mean token ratio of 0.2294.

## The artifact — a retrain, not the original

This entry is a **retrain of the lost checkpoint-36 adapter**. The original adapter (SHA256 `41f0a503…`) was lost with its terminated box and never published. Its numbers are NOT filed anywhere here. The retrained adapter is a new artifact: checkpoint-36, `adapter_model.safetensors` 59,675,960 B, SHA256 `b0c140e4decddb5a0c139c068baf404b24078515614b614db61bffefbf2f2014`, trained on box `halo-expansion-recon19-01` (1x H100 80 GB PCIe, us-west-3). Only the retrained adapter's re-measured numbers are the record.

## Method

- **Recipe:** `configs/logsqueezer-gemma-3-4b-sft.yaml`, a Halo SFT config. LoRA r16 / alpha 32, dropout 0.05, target modules the language-model projections (regex, 238 modules / 0 vision hits), task type CAUSAL_LM, PEFT 0.22.0. 2 epochs, effective batch 16 (4×4), lr 2e-4 cosine, warmup 1 step, max_length 3072, packing false, bf16, seed 617. Trained via the Halo launcher (Halo 1.3.0, image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`). 36/36 steps, train_runtime 236.2 s, train_loss 0.1008, peak GPU memory 73,072 MiB. Training used the train split only — never eval.
  - The staged yaml had four defects, all corrected before firing (staging record §1a): a plain-text SFT build (the #02 crash — the converted conversational file is used instead), `--warmup_ratio` (Halo 1.3.0 rejects it — warmup_steps 1 used), `--max_length 2048` (would truncate 28% of rows — 3072 used), and an absolute output_dir (relative form used). The box yaml is the firing recipe.
  - Gate 0 dry run passed before the SFT; a fit probe passed before the SFT. On the box the SFT ran via `docker run` against the image with the lane mounted at `/ck` (`whitehalo` is not installable on the box; `sudo docker` used).
- **Data:** synthetic, template-generated log data. The SFT train file `data-logsqueezer-train-sft-v1.jsonl` (300 rows, SHA256 `0611578fcad9cb831cc9204b72befd87dbfedeec422ec5f9f72d6e62ccc5e2e1`), the raw train file `logsqueezer-train-v1.jsonl` (300 rows, SHA256 `586d51b595bd005f7524d6bc421d8a251c2d3b9cf61f28994be4555e37afa4e5`), and the frozen eval file `logsqueezer-eval-v1.jsonl` (60 rows, SHA256 `23f071c007fd6f32bce91108342fc7bb424491d79de47323a7c17e2b9a6d6625`) are all preserved and public at `IAmGodIAm/logsqueezer-sft`. All three hashes match the frozen manifest (MANIFEST-FROZEN.md, filed 2026-12-07 before any run, plus a dated 2026-12-08 amendment pinning the base revision and correcting max_length).
- **Eval:** paired base-vs-adapter, same prompts, decoding (temp 0.2, max 512 new tokens) and backend, seeds 617/618/619, N=60 fixtures per seed (261 failure lines, 113 anomaly lines). Output contract `COMPRESSED:\n<compressed log>\nMANIFEST:\n<manifest JSON>`; the scorer is programmatic (exact-substring failure-line preservation + whitespace token ratio + anomaly preservation + manifest accuracy), `eval.py` unmodified (SHA256 `7d50487c6529f911612d306239aced6ea668a2caa69f7e9955aea3f27f4cbb0f`).
- **Verification:** Chancellor PASS (fresh recount written from scratch, stdlib only, no import/copy/reuse of the lane's code — reproduces eval.py exactly, max_abs_diff 0.0 on all six per-seed files, aggregates match to 4 dp). Chamberlain PASS (independent GPU re-run on the same box, own generation script written from scratch, tuned only — preservation 1.0000 and ratio 0.2294, delta 0.00 pp on both frozen metrics at 4 dp; exact mean-ratio delta +0.0068 pp; same PASS verdict).
- **Published artifacts (public, verified by unauthenticated read-back):** adapter https://huggingface.co/IAmGodIAm/logsqueezer-gemma-3-4b-lora (head `53eb4588bd9be1b69fe98e5ec4cc71f16f83a758`; LFS oid `b0c140e4decddb5a0c139c068baf404b24078515614b614db61bffefbf2f2014` = adapter SHA; adapter_config.json SHA256 `33353b9121f6d2c7a68c5f1761fd680763d3423a0708f094df0bfa1363bcb3b6`, 1,208 B; README 6,111 B; NOTICE 96 B, byte-exact); dataset https://huggingface.co/datasets/IAmGodIAm/logsqueezer-sft (head `d2aff0c4ad4616eb1ac953b3ca32a35df04a1a2f`; train + train-sft + eval files re-downloaded and re-hashed, all SHAs MATCH). Gemma §3.1 six conditions ALL MET (verified by unauthenticated public read-back). Base model is under the Gemma Terms of Use; no other license conditions apply.

## Results

MEASURED on 1x H100 PCIe (halo-expansion-recon19-01), seeds 617/618/619, N=60 fixtures per seed (261 failure lines):

| run | preservation | token ratio | anomaly | manifest | invalid |
| --- | --- | --- | --- | --- | --- |
| base 617 | 0.0766 (20/261) | 0.3821 | 0.0000 | 0.0000 | 0 |
| base 618 | 0.0766 (20/261) | 0.3820 | 0.0000 | 0.0000 | 0 |
| base 619 | 0.0766 (20/261) | 0.3822 | 0.0000 | 0.0000 | 0 |
| base mean | 0.0766 | 0.3821 | 0.0000 | 0.0000 | 0 |
| tuned 617 | 1.0000 (261/261) | 0.2294 | 1.0000 | 0.7917 | 0 |
| tuned 618 | 1.0000 (261/261) | 0.2294 | 1.0000 | 0.8000 | 0 |
| tuned 619 | 1.0000 (261/261) | 0.2294 | 1.0000 | 0.7500 | 0 |
| **tuned mean** | **1.0000** (783/783) | **0.2294** | **1.0000** | **0.7806** | **0** |
| **delta vs base** | **+0.9234** | **−0.1527** | **+1.0000** | **+0.7806** | **0** |

Per-kind tuned preservation 1.0000 on pytest, build, and json. Full preservation 60/60 fixtures every seed. Chamberlain re-run per-seed ratio 0.2296/0.2294/0.2294 (mean 0.2294); Chamberlain manifest mean 0.7778.

Frozen bar met on both legs: preservation 1.0000 (≥0.98) AND mean token ratio 0.2294 (≤0.50), with a tuned-vs-base delta required (preservation +0.9234, ratio −0.1527 — not saturation; the base fails the preservation leg on its own).

## Caveats, stated plainly (none changes the verdict)

(1) THIS IS A RETRAIN, NOT THE ORIGINAL ADAPTER. The original numbers are NOT filed; the retrained adapter re-measures 1.0000 on its own new measurement. (2) EVAL IS SYNTHETIC AND SMALL. Template-generated data, N=60 fixtures per seed; a perfect preservation score means the model learned to fold only provably redundant repetition on held-out fixtures, not that it generalizes to real-world agent logs. (3) THE `adapter_config.json` WAS CORRECTED FOR PUBLICATION. The checkpoint's config carried `base_model_name_or_path: "/ck/base"` (a container-local mount path); the published config changes only that one field to `google/gemma-3-4b-it` (original box SHA `684fc1cb…`, 1,195 B; published SHA `33353b91…`, 1,208 B; all LoRA params identical, r16/α32). The correction is stated in the HF model card. (4) THE MANIFEST IS THE SOFT SPOT. Manifest accuracy 0.7806 — build "compiled" counts off by a few on some fixtures. It is secondary and not gated. (5) TEMP-0.2 REPRODUCIBILITY. The tuned adapter's outputs at temp 0.2 reproduce across two independently written harnesses — Chamberlain's fresh predictions score identically to the coordinator's on both frozen metrics (0.00 pp).

## How to reproduce

```
# SFT (Halo 1.3.0, lane mounted at /ck; docker run against
# public.ecr.aws/whitecircle/halo:blackwell-1.3.0 — whitehalo is not
# installable on the box; CONFIG is positional before flags)
halo launch sft /ck/logsqueezer-gemma-3-4b-sft.yaml
# Eval base vs adapter, 3 seeds (harness scripts preserved in the run
# artifacts; eval data public at IAmGodIAm/logsqueezer-sft;
# base re-fetchable from HF at the pinned revision 093f9f388b31de276ce2de164bdc2081324b9767)
bash projects/ft-gemma-19/run_eval.sh
```

Box `halo-expansion-recon19-01` — termination after HF publication is verified by public read-back; termination verified firsthand (status `terminated`, Lambda list empty on two checks ~6 min apart). Terminated 2026-12-09 ~20:10 UTC via Lambda CLI; absent from the Lambda list at 20:11:15 UTC and 20:17:11 UTC (instance `68c63b32245a40209350f6522d697dfd` not present). Burn ≈ $16.3 (launch ~15:53 UTC → terminate 20:10:20 UTC, ≈ 4.29 hr × $3.79/hr; estimate, no billed figure from the Lambda API).

## X post (draft — post at filing, with the writeup link filled in)

LogSqueezer is done: a Gemma-3-4b LoRA that compresses agent tool output to 23% of its tokens while preserving 100% of failure lines (783/783 across 3 seeds). The base drops 92% of them. Frozen bar PASS, Chancellor + Chamberlain verified.

Adapter: https://huggingface.co/IAmGodIAm/logsqueezer-gemma-3-4b-lora
Writeup: https://github.com/IAMGODIAM/halo/blob/ft-gemma-19/competition/WRITEUP.md
