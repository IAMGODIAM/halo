# MANIFEST — FROZEN METRIC — Candidate #19: LogSqueezer

Filed: 2026-12-07 ~23:55 EST, BEFORE any training run (ELITE rule 3).
Entry: Halo candidate #19, track ft-gemma (Gemma 3 4B first choice;
Mistral 7B named alternative, not justified by this lane — see below).
Build deadline: Dec 10, 2026, 5:59 PM ET.

## Frozen metric

- **Primary (pair — both must hold):**
  1. **Failure-line preservation rate** = planted failure lines that
     appear verbatim (exact substring) in the COMPRESSED section /
     all planted failure lines, N=60 fixtures per seed, 261 failure
     lines total per seed (101 pytest + 100 build + 60 JSON/terminal,
     MEASURED). A failure line folded, truncated, or paraphrased away
     is lost.
  2. **Mean token ratio** = mean over fixtures of (whitespace tokens
     in the COMPRESSED section / whitespace tokens in the raw output).
     Token rule frozen in `generate_dataset.token_count`
     (len(text.split())) so the ratio is reproducible on any box with
     stdlib only. The MANIFEST section's own tokens are excluded (it
     is metadata, not compressed log). A Gemma-tokenizer ratio may be
     reported at run time as a secondary diagnostic, never as the
     frozen number.
- Both reported as mean over seeds 617–619, with per-seed values, and
  per-kind (pytest / build / json) preservation and ratio reported
  separately. Invalid outputs (empty COMPRESSED section) count as 0
  preservation for that fixture and are reported separately.
- **Success bar (filed before the run):** tuned preserves **≥98%** of
  failure lines (at most 5 of 261 dropped per seed, mean over seeds)
  **AND** mean token ratio **≤0.50** (≥50% mean token reduction),
  mean over seeds 617–619. The two primaries are a pair: echoing the
  raw log scores preservation 1.0 but ratio 1.0; dropping the failures
  scores ratio ~0 but preservation 0.0. Neither alone passes.
- **Secondary (reported, not gated):** anomaly-line preservation rate
  (113 anomaly lines per seed, MEASURED); manifest accuracy (fraction
  of MANIFEST entries whose count verifies against the raw log under
  its kind rule, with unique R### recovery keys and no "repeat" entry
  folding a preserve line); per-fixture full-preservation rate.
- **Accept/reject sides:** base and tuned reported separately, per
  seed and per kind; a run is void if any seed's predictions file is
  missing rows (missing predictions count as incorrect, never dropped).

## Dataset (frozen)

- Generator: `generate_dataset.py` (stdlib only, deterministic).
  Re-running it reproduces byte-identical files (verified 2026-12-07:
  two consecutive runs, identical SHA256).
- Train: `data/train.jsonl` — **300 rows MEASURED**
  (100 pytest + 100 build + 100 JSON/terminal).
  Failure lines 1,350 MEASURED (550 pytest + 500 build + 300 json);
  anomaly lines 572 MEASURED (172 + 200 + 200).
  Mean gold token ratio 0.228 MEASURED (pytest 0.223, build 0.196,
  json 0.265); raw prompts mean 380 / 405 / 262 whitespace tokens.
  SHA256: `586d51b595bd005f7524d6bc421d8a251c2d3b9cf61f28994be4555e37afa4e5`
- Held-out (sealed): `data/eval.jsonl` — **60 rows MEASURED**
  (20 pytest + 20 build + 20 JSON/terminal).
  Failure lines 261 MEASURED (101 pytest + 100 build + 60 json);
  anomaly lines 113 MEASURED (33 + 40 + 40).
  Mean gold token ratio 0.229 MEASURED (pytest 0.220, build 0.193,
  json 0.275); worst single-fixture gold ratio 0.312 MEASURED — every
  gold fixture clears the 0.50 bar with headroom, so the bar tests the
  model, not the reference.
  SHA256: `23f071c007fd6f32bce91108342fc7bb424491d79de47323a7c17e2b9a6d6625`
- Disjointness (by construction, verified programmatically 2026-12-07):
  slot pools (module names, test names, file names, error names,
  hosts, numeric ranges) are disjoint per split; zero shared
  failure/anomaly lines across splits, zero identical raw logs, zero
  eval failure/anomaly lines appearing as substrings in any train raw
  log. The generator refuses to overwrite `eval.jsonl` without
  `--regenerate`, and any regeneration changes the hash above — if the
  hash changes, this manifest is void and must be re-filed.
- Prompt format: single shared `build_prompt` in `generate_dataset.py`
  (compress instruction + RAW OUTPUT + trailing "COMPRESSED:" cue).
  The ground truth is never in the prompt.

## Grading

- Scorer / harness: `eval.py` (stdlib only). Preservation is an exact
  substring check of each planted failure/anomaly line in the
  COMPRESSED section; ratio is the frozen whitespace-token rule;
  manifest entries verify under the frozen kind rules
  (`generate_dataset.verify_manifest_entry`: "repeat" = exact
  occurrences of the line; "passed" = count of lines containing
  " PASSED ["; "compiled" = count of lines containing
  "Building CXX object"). Prediction generation:
  `generate_predictions.py` (vLLM if present, else transformers).
  Eval driver: `run_eval.sh`.
- Generation: temperature 0.2 (ft-mistral judge lane pattern), max 512
  new tokens (a compressed log + manifest runs ~150-250 whitespace
  tokens; 512 leaves headroom so the MANIFEST section is not
  truncated), seeds 617 / 618 / 619.
- Scorer self-test (MEASURED, build-prep time, `eval.py --selftest`):
  gold predictions → preservation 261/261 (1.0000), ratio 0.2294,
  anomaly 1.0000, manifest 1.0000, invalid 0; identity (raw log
  echoed) → preservation 1.0000 but ratio 1.0000, manifest 0.0000;
  truncated (all preserve lines removed) → preservation 0/261,
  ratio 0.8599; garbage prose → preservation 0/261; empty →
  invalid 60/60; drop-one-failure-line → preservation 201/261
  (0.7701), manifest 1.0000; bad-count manifest → preservation
  1.0000, manifest accuracy 0.0000. The scorer discriminates on every
  axis, and the two primaries are independent (a bad manifest does not
  move preservation; a dropped line does not move the manifest).
  Aggregate path verified: gold × 3 seeds → preservation 1.0000,
  ratio 0.2294.
- SFT text build smoke-tested (no torch needed): 300 rows, whitespace
  tokens per SFT text mean 505 / max 642 — inside max_len 2048 with
  headroom; eval prompts mean 405 / max 520 whitespace tokens.

## Baseline

- **Base model preservation rate and token ratio: NOT MEASURED.** No
  GPU and no torch on the build-prep box; the baseline is measured at
  run time by `run_eval.sh` before any tuned claim is made. Nothing
  in this manifest quotes a base number. (External context only,
  DESIGN: Pithio's maker reports his heuristic compressor at 29%
  fewer input tokens with accuracy 86.5% → 91.8% on 171
  developer-output questions — the maker's self-reported numbers, not
  ours, not on our eval set, and a heuristic, not a learned model.)

## Base model + revision

- First choice: `google/gemma-3-4b-it`, revision NOT MEASURED (not yet
  downloaded; pin the revision at download time and amend this manifest
  with the commit hash before training). Precedent MEASURED on the
  programme: Gemma 4B loads AND trains under Halo 1.3.0 on one H100
  (C5 lane, Dec 7).
- Fallback (ungated, Apache-2.0): `Qwen/Qwen2.5-3B-Instruct`. Do NOT fall
  back to Llama-3.2-3B — its HF download is token-gated.
- Named alternative, NOT justified by this lane:
  `mistralai/Mistral-7B-Instruct-v0.3`. Gemma 4B is smaller (the
  inline-in-the-agent-loop story this entry sells), already proven on
  the programme, and a 7B doubles inference cost for a compression
  task. Use Mistral only on a PM ruling, and amend this manifest first.
- Download lane: curl, revision-pinned. huggingface_hub 2.6.0 cannot
  download on the boxes (ft-mistral lane, Dec 7).

## Training recipe (frozen)

- LoRA SFT, Halo 1.3.0 only, Hopper/Blackwell. r=16, alpha=32, dropout
  0.05; lr 2e-4 cosine, warmup 0.03; **2 epochs** (1–2 permitted by the
  recon; 2 filed); per-device batch 4, grad-accum 4 (effective 16);
  bf16; max_len 2048 (not 1024 — a raw-log prompt runs 221–520
  whitespace tokens MEASURED, plus a ~150–250-token gold output);
  target modules q/k/v/o/gate/up/down. Train seed 617.
  Script: `train.sh`. Training data is `data/train.jsonl` ONLY.

## Distinctness (filed plainly)

- Overlap with Pithio (Show HN Dec 5, 2026) is mechanism-level only:
  Pithio is heuristic (fold repeats, truncate, regex); this entry is a
  fine-tuned model doing semantic compression with a verifiable
  guarantee that every failure line survives. Stated plainly in the
  submission writeup, not hidden.
- Distinct from #15 (tool-failure verifier): that one judges whether a
  tool output can be trusted (TRUST / RETRY / SWITCH-TOOL / ABSTAIN);
  this one compresses the output without losing the failure lines.
  Different input contract, different output, different metric.

## Run-time amendments (2026-12-08, BEFORE training — dated, evidence-backed)

- **Base revision PINNED:** `093f9f388b31de276ce2de164bdc2081324b9767`
  (main-branch commit SHA of `google/gemma-3-4b-it`; the same revision
  #14/#17 pinned and verified on box 2). Local weights reused read-only
  from the box-2 copy (`sra17-self-report-auditor/base/gemma-3-4b-it`),
  safetensors SHA256 verified firsthand against #14's verify.json:
  `eb5fd5e97ddd07b56778733e9653c07312529cb00980a318fc3e1c4e3b5a8f1f`
  (model-00001) and `fdde0e5aa5ced0fa203b3d50f4ab78168b7e3a3e08c6349f5cc9326666e1bb13`
  (model-00002) — exact match. Loaded offline (HF_HUB_OFFLINE=1).
- **max_length 2048 → 3072:** the frozen 2048 rested on a whitespace-token
  smoke test (mean 505 / max 642 ws tokens). Firsthand probe on the run
  box (`scripts/probe_template.py`, Gemma tokenizer, rendered
  conversations): mean 1821 / max 2427 tokenizer tokens, 83/300 rows over
  2048. Firing at 2048 would have truncated 28% of rows (assistant
  manifest tails cut). 3072 covers the longest row with headroom. Frozen
  metric, recipe values, and training semantics unchanged; this corrects
  a falsified premise, it does not change what is measured.

## What would void this freeze

- Any change to `data/eval.jsonl` (hash mismatch), any training on eval
  rows, any scorer change after the run starts, any base-model
  substitution without amending the revision line above. A voided freeze
  is re-filed, never silently edited.
