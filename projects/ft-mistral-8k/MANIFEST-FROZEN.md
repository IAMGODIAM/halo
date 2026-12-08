# MANIFEST — FROZEN — 8-K Event Classifier (A3)

**Filed:** 2026-12-08 ~02:45 EST, before any training run. **Lane:** direct run,
box 2 (halo-grpo-b200-02, 150.136.46.43), GPU 0 ONLY. **Runner:** 8-K build runner.
**Status:** FROZEN. Do not edit the metric, eval set, scorer, or base below mid-run.
Any change requires a PM-filed amendment; the run is void if the frozen lines change.

## Entry

- **Candidate:** 8-K Event Classifier (A3) — `halo-public-data-expansion-2026-12-07.md`, Angle 3a.
- **Track:** ft-mistral. **Base:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`,
  revision `fb3313d27dd71163eb24636a1845883489b542f2` (current HEAD sha, verified
  via HF API 2026-12-08; the same revision the proven ft-mistral judge lane used).
  License Apache 2.0 (per the ft-mistral manifest, verified from the model card).
- **Task:** given an 8-K filing excerpt, output exactly one label —
  `earnings`, `leadership change`, `acquisition`, `bankruptcy`, `other` — and
  name the affected surface (the Item number is part of the label construction).

## Frozen metric (ELITE rule 3)

- **Primary:** classification **accuracy** and **macro-F1** on the held-out eval set,
  base vs tuned, 3 seeds (617–619), N=300 per seed.
- **Eval set:** `data/eval.jsonl`, N=300, 60 per class × 5 classes,
  sha256 `6ee903578f3ee5a2e45e5b381d13f312cf3e9d597afea793e8a89676cb0d92e3`.
  Filing dates 2025-01-02..2025-09-05. Frozen list hashed before the run; never trained on.
- **Train set:** `data/train.jsonl`, N=1250, 250 per class × 5 classes,
  sha256 `fc81fbcf52c0993ceb2532d4e3ce4faa7e82c9873277464d229a2a071be47e7b`.
  Filing dates 2021-01-04..2024-01-08.
- **Time split:** train filings all < 2025-01-01; eval filings all >= 2025-01-01.
  Accession overlap train/eval: **0** (verified 2026-12-08). Within-file duplicate
  accessions are same-filing/different-item pairs only (train 1, eval 2);
  no (accession, item) pair repeats.
- **Labels exact by construction:** the filing's own EFTS `items` list plus the
  excerpt taken from that Item's section in the primary 8-K document.
  earnings=Item 2.02, leadership change=Item 5.02, acquisition=Item 2.01,
  bankruptcy=Item 1.03, other=Item 8.01.
- **Generation (frozen):** temperature 0.2, top_p 0.95, do_sample True,
  max_new_tokens 32. Prompt render: pinned system message
  `Classify the filing event. Answer with exactly one label.` + the frozen
  instruction + excerpt (same render in training and eval).
- **Scorer (frozen, `eval.py` + independent `recount.py`):** first label found
  in the generation (regex word-boundary match, `leadership change` checked
  before single words); no label found = invalid, counts as wrong.
  Accuracy = correct / 300. Macro-F1 = mean of per-class F1.
  Secondary (reported separately, not the bar): per-class recall.
- **Seeds:** training seeds 617/618/619 (one LoRA adapter per seed);
  eval sampling seed matches the adapter seed; base evaluated at sampling
  seeds 617/618/619. Means are over the 3 seeds.
- **Success bar (PASS, all three legs):**
  1. tuned mean accuracy ≥ 0.85, AND
  2. tuned mean macro-F1 ≥ 0.80, AND
  3. tuned mean accuracy ≥ base mean accuracy + 15 pp.
  Any leg missed = BAR NOT MET. No partial pass.
- **Draft-metric resolution (filed plainly):** the draft said "N=300 (100 per
  class)" with 5 classes, which is arithmetically inconsistent (5×100=500).
  Frozen as N=300, 60 per class × 5 classes, preserving the headline N=300
  and balanced classes. The draft's N=300 governs; the per-class count follows.

## Data provenance (MEASURED)

- **Source:** SEC EDGAR, public domain, free, no key, no signup.
  EFTS full-text search (`efts.sec.gov/LATEST/search-index`, filings since 2001)
  for candidate 8-Ks by Item phrase; primary documents from
  `sec.gov/Archives/edgar/data/` via each filing's `index.json`.
  Descriptive User-Agent (`E5-Enclave-Research israel@e5enclave.com`),
  ≤10 req/s (pull ran ~4–8 req/s). Pull script: `pull_edgar.py`.
- **Pull log:** `pull.log`. Per-class kept/fails (download/extract fails):
  train earnings 250/6, leadership 250/2, acquisition 250/15, bankruptcy 250/20,
  other 250/7; eval earnings 60/1, leadership 60/1, acquisition 60/1,
  bankruptcy 60/5, other 60/5.
- **Excerpt rule:** longest clean segment starting at the target `Item X.XX`
  heading, cut at the next Item heading, ≤2500 chars, ≥300 chars (TOC hits
  yield near-empty segments and are skipped by the longest-segment rule).
  Spot-checked 2026-12-08: bankruptcy excerpt opens
  "Item 1.03. Bankruptcy or Receivership. Chapter 11 Filing…" — correct.
- **Known eval property (not a defect):** Item 8.01 ("other") filings sometimes
  describe acquisition *discussions*; the gold label is the filing's item by
  construction, so a model answering "acquisition" on such an excerpt is
  scored wrong. This is inherent to the label-by-construction design and is
  stated here before the run, not discovered after it.

## Training plan (recorded, not frozen — hyperparameters may not change the metric)

- LoRA r=64, alpha=128, dropout 0.05; targets = ft-mistral language_model regex
  (vision tower excluded); lr 1e-4 cosine, warmup 3, 2 epochs, per-device
  batch 4 × grad-accum 4 (effective 16), bf16, max_len 1024, packing false.
- SFT text: chat-template render (pinned system + user prompt + gold label) + `</s>`.
- Stack (same as recon15 on this box): torch 2.11.0+cu128, transformers 5.27.0,
  trl 1.19.0, peft 0.22.0, Python 3.12 via uv. Venv `~/recon8k/venv`.
- Note: `AutoModelForCausalLM` does NOT load this model in transformers 5.27
  (smoke-tested 2026-12-08); `Mistral3ForConditionalGeneration` is the load path
  (fallback coded in `train.py`/`eval.py`); smoke generation returned `earnings`
  on a dummy 2.02 prompt. Base inference peak 17,039 MiB.

## Baselines (NOT MEASURED — filled by the run)

| arm | seed | accuracy | macro-F1 | invalid |
|-----|------|----------|----------|---------|
| base | 617 | — | — | — |
| base | 618 | — | — | — |
| base | 619 | — | — | — |
| base mean | | — | — | — |
| tuned | 617 | — | — | — |
| tuned | 618 | — | — | — |
| tuned | 619 | — | — | — |
| tuned mean | | — | — | — |

## Preservation

- Prediction files + score JSONs: `~/recon8k/runs/` on the box (host-mounted disk)
  AND copied to the local workspace `run-b200/` beside the findings file,
  with SHA256s recorded in the findings. Adapters preserved the same way.
  Nothing lives only inside a container (no container is used for train/eval).
- Box is NOT terminated. GPU 0 only. $0 new spend.

## ELITE status

| rule | status |
|---|---|
| 1. Status on every number | This manifest labels every number MEASURED / DESIGN / NOT MEASURED |
| 2. Design numbers barred unless run output cited | No design number leaves this manifest without its run file |
| 3. One frozen programmatic metric, filed before the run | This file, filed before any training run |
| 4. Second-seat recount before Chancellor PASS/flip | NOT DONE — `recount.py` runs after eval; no PASS may proceed before it |
| 5. Recovery as a measured rate | N/A (no recovery run) |
| 6. Volume/scale/recovery in tables | Findings file; no claim on single-seed greedy |
| 7. Speed measured | Train/eval wall times recorded by the run, NOT MEASURED yet |
| 8. Every number with its N | N=300 eval, N=1250 train, 3 seeds |
| 9. Counts re-read before quoting | Train/eval counts + hashes verified on the box 2026-12-08 |
