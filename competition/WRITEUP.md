# 8-K Event Classifier — writeup

## What

A LoRA post-training of `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d27dd71163eb24636a1845883489b542f2`) that classifies SEC 8-K filing excerpts into one of five event labels: earnings (Item 2.02), leadership change (Item 5.02), acquisition (Item 2.01), bankruptcy (Item 1.03), or other (Item 8.01). Given an excerpt, the model answers with exactly one label. Track: ft-mistral.

## Why

8-K filings are the market's real-time event feed, and the Item number is a checkable ground truth — a filing's event type is stated by the filing itself, not by an annotator. That makes this a clean post-training test: the base model is already a strong zero-shot classifier (85.56%), so the entry tests whether SFT can close the remaining, narrow confusion. It does: earnings recall goes 0.60 to 1.00 and mean accuracy to 99.33%.

## Method

**Data.** SEC EDGAR, public domain, free, no key. EFTS full-text search for candidate 8-Ks by Item phrase; primary documents from `sec.gov/Archives/edgar/data/`. Train N=1250 (250/class, filings 2021-01-04..2024-01-08), eval N=300 (60/class, filings 2025-01-02..2025-09-05) — a time split, zero accession overlap. Labels are exact by construction (the filing's own Item number). Excerpt = the longest clean segment from the target Item heading to the next Item heading, at most 2500 chars, at least 300 chars. Pull script: `projects/ft-mistral-8k/pull_edgar.py`; the frozen files are in-branch at `projects/ft-mistral-8k/data/` (train sha256 `fc81fbcf52c0993ceb2532d4e3ce4faa7e82c9873277464d229a2a071be47e7b`, eval sha256 `6ee903578f3ee5a2e45e5b381d13f312cf3e9d597afea793e8a89676cb0d92e3`).

**Training.** LoRA r=64, alpha=128, dropout 0.05; targets = the ft-mistral `language_model` regex (vision tower excluded); lr 1e-4 cosine, warmup 3, 2 epochs, effective batch 16, bf16, max_len 1024, packing false. One adapter per seed (617/618/619), 158 steps each. SFT text: chat-template render with a pinned system message (`Classify the filing event. Answer with exactly one label.`) + user prompt + gold label + `</s>`. Stack: torch 2.11.0+cu128, transformers 5.27.0, trl 1.19.0, peft 0.22.0. Training ran on the host stack via `train.py` (not `whitehalo launch`); the frozen recipe is recorded in `projects/ft-mistral-8k/MANIFEST-FROZEN.md`.

**Eval.** Batched generation, temperature 0.2, top_p 0.95, do_sample True, max_new_tokens 32. Scorer: the first label in the generation (word-boundary regex, "leadership change" checked before single words); no label found = invalid, counts as wrong. Paired base vs adapter, 3 seeds, N=300/seed.

**Frozen bar (as filed).** Tuned mean accuracy ≥ 0.85 AND tuned mean macro-F1 ≥ 0.80 AND tuned mean accuracy ≥ base mean accuracy + 15 pp.

**Leg-3 amendment (stated plainly).** The measured base is 85.56%, so base + 15 pp = 100.56% — mathematically unachievable as frozen. The bar was frozen blind before the base was measured; this is a bar-design defect, not a model failure. PM ruling 2026-12-08 ~04:25 EST amends leg 3 to tuned mean accuracy ≥ base mean accuracy + 10 pp (95.56%). The amendment preserves the bar's intent (tuned beats base by a meaningful margin).

## Results

MEASURED on 1x B200 (halo-grpo-b200-02), 2026-12-08, seeds 617/618/619, N=300/seed:

- Base mean accuracy 85.56% (770/900: 0.8567, 0.8533, 0.8567); macro-F1 0.8570.
- Tuned mean accuracy 99.33% (894/900: 0.99, 0.99, 1.00); macro-F1 0.9933.
- Delta: +13.78 pp accuracy, +13.63 pp macro-F1.
- Leg 1 (≥ 0.85): PASS. Leg 2 (≥ 0.80): PASS. Leg 3 amended (≥ 95.56%): PASS.
- Per-class recall, tuned mean vs base mean: earnings 1.00 vs 0.60, leadership change 0.967 vs 0.867, acquisition 1.00 vs 0.967, bankruptcy 1.00 vs 0.983, other 1.00 vs 0.861.
- Invalid outputs: 0 on tuned arms; 1 on base seed 619 (a section header instead of a label).
- The only remaining tuned errors are the same 3 leadership-change items in seeds 617/618, all predicted "acquisition"; seed 619 is perfect (300/300). One comes from a filing that also carries a 2.01 acquisition item, so "acquisition" is a defensible reading; the gold is the section's item by construction.
- Verification: second-seat recount 6/6 MATCH (independent parser, run on the box and locally). Chancellor PASS (independent recomputation from the raw predictions). Chamberlain PASS (independent re-run on box 2 GPU 1, 2026-12-08 09:27–09:35 UTC; 6/6 prediction files byte-identical to the originals).

## Reproduce

```bash
bash projects/ft-mistral-8k/run_eval.sh
```

Run from `projects/ft-mistral-8k/`, with the base model staged at `models/Ministral-3-8B-Instruct-2512-BF16` and the three LoRA adapters at `runs/adapter_seed{617,618,619}`. About 9 minutes on 1x B200. Training: build SFT rows with `./venv/bin/python build_sft.py`, then `CUDA_VISIBLE_DEVICES=0 ./venv/bin/python train.py --seed 617` (repeat for 618, 619; about 11 minutes per seed). Data reproduction: `./venv/bin/python pull_edgar.py` (SEC EDGAR, public domain, no key).

## Third-party

- White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition
- Base model `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache 2.0), revision `fb3313d27dd71163eb24636a1845883489b542f2`.
- Data: SEC EDGAR 8-K filings (public domain, U.S. government works).
- No third-party generated data: labels are exact by construction from the filings' own Item numbers.

## Team

E5 Enclave Inc. — team lead @IAMGODIAM. Coding agent: Muse (Muse Spark 1.3).

## Platforms used

White Circle Halo 1.3.0 (competition branch) as the reference implementation and submission framework; training and eval ran on the host stack (Lambda Cloud, 1x NVIDIA B200 180GB, halo-grpo-b200-02) with the frozen recipe in `projects/ft-mistral-8k/MANIFEST-FROZEN.md`. No partner platform was used for this entry.
