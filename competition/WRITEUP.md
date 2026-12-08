# Structured-Output Reliability: LoRA Post-Training of Gemma-3-4b-it for Exact JSON

**Track:** ft-gemma · **Base model:** google/gemma-3-4b-it (revision `093f9f388b31de276ce2de164bdc2081324b9767`) · **Entry:** recon #13 · **Status:** DRAFT — `final_review: false`

## What

We post-trained Gemma-3-4b-it with a LoRA SFT recipe in Halo to emit exact, schema-valid JSON. Given a task and an input text, the model returns one JSON object with exact-match field values: a classify label, extracted entities, or a tool call with arguments. No code fences, no prose, no wrong field values.

## Why

Small models routinely break structured output. The base model wraps JSON in code fences, invents labels, and fills fields with the wrong values — `$74.25` where the gold is `74.25`, a `location` where the gold is `null`. Every broken output is a downstream failure: a parser crash, a wrong database write, a tool called with the wrong arguments. Structured output is the contract between a model and the system around it, and a 4B model that honors it 98.20% of the time turns that contract from a hope into something you can build on.

## Method

**Data (synthetic, template-generated, deterministic).** `generate_dataset.py` (stdlib only) builds the data from templates with disjoint slot pools: train uses order-id prefix `ORD-T`, eval uses `ORD-E`; eval-only phrasings (classify template 5, entity templates 8–11, toolcall template 5) have zero hits in train text. Train: 4,500 rows (classify 1,800 / entities 1,350 / toolcall 1,350), SHA256 `14639c3a8f4b49606ac77d75b08396ad886a368a441bbad2959030cb053760f3`. Sealed eval: 500 rows (classify 200 / entities 150 / toolcall 150), SHA256 `86c44de6ce89847684e339c6d7a532898fbc4157e6cfc19db3967b16ae2f9c47`. The eval set was never trained on.

**Training (frozen recipe).** LoRA r=16, α=32, dropout 0.05; lr 2e-4 cosine, warmup 17 steps; 2 epochs; per-device batch 8, grad-accum 2 (effective 16); bf16; max_len 1024; train seed 617; target modules q/k/v/o/gate/up/down on the language model only (vision tower not LoRA-trained). The `trl sft` CLI cannot load a local `.jsonl` path in TRL 1.14.2, so the identical config ran through the `SFTTrainer` API (`train_trl.py`, via `train_run2.sh`). 564/564 steps, 384.19 s wall, train loss 0.1524, mean token accuracy 0.9657. Adapter: 29,802,496 params, 476/476 tensors non-zero, SHA256 `49c5ade4fee3d831113d40695d08574e673d6b435bc3f4e141ef8f418b724aa2` (119,280,712 B).

**Evaluation (frozen harness, programmatic scorer).** `generate_predictions.py` (temperature 0.2, max 256 new tokens; transformers backend — vLLM is not installed in the Halo 1.3.0 container) + `eval.py` (strict `json.loads` after stripping whitespace; code fences, prose, or trailing explanation score invalid; fully-correct = parsed output deep-equals the gold JSON object exactly, all fields including nulls; no partial credit, no fuzzy matching, no LLM judge), driven by `run_eval.sh`. Scorer self-test in build-prep: gold outputs 500/500 = 100.0% fully-correct; a constructed corrupted set scores exactly its constructed split (166/500 fully-correct, 333/500 parse-valid), so the scorer discriminates. Frozen bar, filed before any training run: tuned fully-correct beats base by ≥20 percentage points on the mean over seeds 617–619, AND tuned parse-valid ≥95%.

## Results

MEASURED on 1x B200 (halo-grpo-b200-02, GPU 6), N=500 per seed, seeds 617/618/619.

| Arm | Seed 617 | Seed 618 | Seed 619 | Mean |
|---|---|---|---|---|
| Base fully-correct | 27.20% (136/500) | 27.60% (138/500) | 28.40% (142/500) | **27.73% (416/1,500)** |
| Base parse-valid | 75.80% (379/500) | 75.60% (378/500) | 76.20% (381/500) | **75.87%** |
| Tuned fully-correct | 98.20% (491/500) | 98.20% (491/500) | 98.20% (491/500) | **98.20% (1,473/1,500)** |
| Tuned parse-valid | 100.00% (500/500) | 100.00% (500/500) | 100.00% (500/500) | **100.00%** |

Delta: fully-correct **+70.47 percentage points**, parse-valid +24.13 pp. **PASS on both legs of the frozen bar** (delta ≥ +20 pp; tuned parse-valid ≥ 95%).

Per-task tuned (mean over seeds): classify 96.00% (576/600), entities 100.00% (450/450), toolcall 99.33% (447/450). Per-task base: classify 0.50% (1/600), entities 26.89% (121/450), toolcall 64.89% (292/450). The base is not saturated — classify is a near-clean 0.5% to beat — and the eval discriminates.

**Tuned predictions are byte-identical across all three seeds** (SHA256 `ce2065a1b844d6e90a3f5ec7023051d848397f20aac8463d38ac6248b97c0303` for all three files): the same 491/500 on every seed, the same 9 misses (8 classify + 1 toolcall). At temperature 0.2 the tuned model is deterministic on this eval set. Base predictions differ per seed (three distinct hashes).

**Verification.** Second-seat recount MATCH: an independent tally from the raw score JSONs, with parse-validity re-derived from the raw predictions on all 3,000 rows, reproduces every number above exactly. Chancellor-function verification PASS (re-pulled raw outputs, verified against the frozen bar). Chamberlain independent re-run PASS (2026-12-08 09:35–10:05 UTC, box 2 GPUs 0 + 6): re-generated tuned predictions byte-identical to the lane's on all three seeds (SHA256 `ce2065a1…`) and base seed 617 byte-identical (SHA256 `fb6f7916…`); Chamberlain scores byte-identical to the lane's scores on all four arms and the tuned aggregate identical (SHA256 `9153519b…`). All 15 prediction/score/aggregate/adapter SHA256s re-verified identical between box and workspace copy.

**Limits, stated plainly.** (1) The three seeds do not measure sampling variance for the tuned model — it is deterministic at temperature 0.2 on this eval set, so per-seed agreement is a determinism observation, not three independent draws. (2) The eval is a fixed 500-row synthetic set; templates are shared between train and eval splits (with disjoint slot pools and eval-only phrasings), so 98.20% measures reliability on the frozen distribution, not on unseen real-world JSON tasks. A harder, out-of-distribution eval would be needed to rank this entry against other high scorers.

## Reproduce

```bash
bash projects/recon13-structured-output/run_eval.sh
```

Needs 1 GPU on the competition image with the staged base model and adapter checkpoint. Training: `bash projects/recon13-structured-output/train_run2.sh`. Generation wall time: base ~519 s per seed, tuned ~819–851 s per seed on B200 (tuned runs are slower because the tuned model emits full, well-formed JSON on nearly every row); total generation ~67 min for all six arms. Scoring is stdlib-only and runs on the host.

## Third-party

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition. Base model google/gemma-3-4b-it (Gemma license), revision `093f9f388b31de276ce2de164bdc2081324b9767`. No other third-party model generated data or judged outputs — the dataset is template-generated and the scorer is programmatic. Precedent cited in the frozen manifest is design context only (Hamolia 2026: 53.0% → 91.8% on labels after training on 5,000 examples) — not our measurement, not our claim.

## Team

- Team lead: @IAMGODIAM
- Coding agents: Muse (Muse Spark 1.3)
- Competition terms read and accepted by: @IAMGODIAM, 2026-12-05

## Platforms used

- **White Circle Halo 1.3.0** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` container) — training (TRL 1.14.2 / PEFT 0.22.0 / transformers 5.24.1, torch 2.11.0+cu130) and generation (transformers fallback; vLLM not installed in the container).
- **Lambda Cloud** — 1x NVIDIA B200 180GB (`halo-grpo-b200-02`, GPU 6) for training and all eval generation.
- **Hugging Face Hub** — base model `google/gemma-3-4b-it` (gated; access granted), revision-pinned. Adapter and dataset publication to Hugging Face is owed as a filing gate; neither exists yet.
