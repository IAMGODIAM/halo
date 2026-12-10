# MANIFEST — FROZEN (candidate #20: API Breaking-Change Classifier, ft-mistral)

**Frozen:** 2026-12-07 (build-prep lane). **Written BEFORE any training run** (ELITE rule 3).
No training has run. No weights have been downloaded. No eval has been run.
Base and tuned scores below are NOT MEASURED until the run lands and is
second-seat recounted from the raw output files.

## Dataset

| file | rows | sha256 |
|---|---|---|
| `train.jsonl` | 1,500 (500 per class) | `ea8bcde80eec0d274a9cb7a635b8d25ab5021810cf7844fc7535ba26091762dd` |
| `eval.jsonl` | 300 (100 per class) | `e3c840ebd590b563f6e20844c62cd53272908f1b41c8ed5123dbcfb770609689` |
| `train_sft.jsonl` | 1,689 (1,500 classify + 189 call-site) | `5e79c9671b60310482d9b65164f085164d25f400a0b3d2d883f47bbf8de705c4` |
| `build_dataset.py` | generator (regenerates all three files) | `a663b19cd73067f74c9551726e0f829a30fe0b894f3a1b6d3b2098b1aad7af31` |
| `eval.py` | deterministic scorer + harness | `4c5f5e880f53329e0d6c384240384c34ebd95cf765290ba9203e7ab98241321a` |
| `generate_predictions.py` | GPU generation (vLLM / transformers) | `7e03d9abe312c9d43c4d548d8ef9511e6bd7c28c1813349a5c03e2483ea50736` |
| `run_eval.sh` | base-vs-tuned driver, seeds 617-619 | `cc17026b0171031c66715f769735631b417c4a7d124f3fcc29b4d89bc74be748` |
| `ministral3-8b-sft.yaml` | LoRA SFT recipe | `e340e6cccbd8468af79a597208e9b24ddec8ce398449ba1fdb566eb0c8bc420f` |

- **Train/eval split:** train = 1,500 synthetic diffs from 6 TRAIN specs
  (LedgerAPI, ShipTrack, NoteHub, FitLog, MenuBoard, TicketDesk); eval =
  300 synthetic diffs from 3 EVAL specs (PayGate, WeatherDeck, BookShelf).
  Disjoint by construction: no service, no endpoint path, no
  (service, endpoint, field) triple, and no diff_text shared across
  splits. Verified by assertion in `build_dataset.py` (fails the build
  otherwise). Regeneration is byte-identical (verified 2026-12-07 via
  `--check`); if any hash above changes, this manifest is void and must
  be re-filed.
- **Labels exact by construction:** the generator applies a known change
  operation to a known spec; the label IS the operation. No teacher model,
  no human labelling. All rows carry `synthetic: true` and must never be
  quoted as real API changes.
- **Change operations (20):** BREAKING x8 — rename a response field,
  remove a query parameter, change a request-field type, remove a response
  field, make an optional parameter/field required, remove an enum value,
  remove an endpoint, change auth (API key → OAuth bearer). NON-BREAKING
  x7 — add an optional response field, add an optional query parameter,
  add an enum value, deprecate an endpoint (still functional), widen a
  constraint, add an optional request field, add pagination. NEW-FEATURE
  x5 — add an endpoint, add an operation on an existing path, add a
  resource collection, add a webhook event, add a nested sub-resource.
  Every operation is represented near-evenly in both splits (train:
  62-63 per BREAKING op, 71-72 per NON-BREAKING op, 100 per NEW-FEATURE
  op; eval: 12-13 / 14-15 / 20).
- **Leak controls (in the generator, not prose):** version numbers are
  drawn independent of label (old ∈ {1.3.0, 1.4.0, 1.4.2}, new ∈
  {1.4.1, 1.5.0, 2.0.0}); diff text never contains the words "breaking",
  "non-breaking" or "new feature" (asserted). The version bump therefore
  cannot leak the class.
- **Call-site mode (secondary only):** 189 train rows and 39 eval rows
  (rename_field 13, remove_param 13, change_type 13) carry a
  `call_site` + `corrected_call` pair — the minimal corrected call,
  derived by the same transform that produced the diff. The call-site
  metric is a diagnostic, NOT part of the frozen metric.

## Frozen metric (one programmatic metric)

**Primary:** classification accuracy + macro-F1 across the 3 classes
(BREAKING / NON-BREAKING / NEW-FEATURE) on the sealed 300-item diff set,
N=300 per seed, mean over seeds 617, 618, 619, base vs tuned.
A prediction counts only when its `CLASS:` line names one of the three
labels; anything else (no CLASS line, a fourth label, prose only) is
UNPARSEABLE and counts as wrong for its gold class. Missing predictions
count as incorrect, never dropped.

**Secondary (reported separately, never folded into the primary):**
breaking-change recall (the safety-critical side — a missed break ships
silently) and non-breaking precision (the spam side — a false break
spams PRs); surface accuracy (endpoint path AND field named correctly);
fully-correct rate (class AND surface right). Call-site exact-match rate
on the 39 eval rows that carry a call-site pair (secondary diagnostic).

**Eval settings (frozen):** eval temperature 0.2, top_p 0.95 (ft-mistral
judge lane pattern), max_new_tokens 128, seeds 617-619. Prompt format
frozen in `build_dataset.py` (`build_prompt` / `gold_output`; call-site
mode: `build_callsite_prompt` / `gold_callsite_output`).

**Grading script:** `eval.py` in this directory
(`python3 eval.py --predictions preds-<seed>.jsonl --arm <base|tuned>
--seed <seed> --out score.json`; `--aggregate` for the 3-seed mean).
Harness: `generate_predictions.py` + `run_eval.sh`.

**Scorer verification (MEASURED, CPU, this lane):**
- Gold answers score 300/300, accuracy 1.0, macro-F1 1.0, surface 300/300,
  fully-correct 300/300 (`score-gold-selfcheck.json`).
- Gold call-site answers score 39/39 exact match
  (`score-gold-callsite-selfcheck.json`).
- Corrupted answers (30 label flips, 10 per class in rotation, + 15
  broken surfaces): accuracy exactly 270/300 (0.90), macro-F1 exactly
  0.90 (per class P=R=0.9), surface exactly 285/300 (0.95),
  fully-correct exactly 255/300 (0.85) — all four match the constructed
  expectations. The scorer discriminates.
- Garbage probe (5 unparseable predictions + 295 gold): accuracy
  295/300 (0.9833), unparseable 5. Unparseable outputs count as wrong.

## Baselines

| baseline | status | value |
|---|---|---|
| Base model (Ministral 3 8B, eval N=300 x 3 seeds) | NOT MEASURED | measured at run time, before any tuned claim |
| Tuned model (eval N=300 x 3 seeds) | NOT MEASURED | measured at run time |
| Chance (3-class) | MEASURED (arithmetic) | 33.3% accuracy; macro-F1 0.333 at chance |
| External context (NOT our baseline, NOT our claim) | SOURCE'S FIGURES | YC Fall 2026 RFS #13 (Harsha Gaddipati): "over 30% of our service downtime was due to external api/package changes going unnoticed" (his AWS experience, as quoted in the RFS). Builder corroboration (Syed Moinuddin, Invar build notes): an npm study finding "breaking changes surfaced as real defects in 11.7% of the client packages it examined". Both figures are the sources', not ours — cite them as such, never as our measurement. |

## Success bar (filed threshold, DESIGN)

Tuned mean accuracy >= 80% (240/300) over seeds 617-619 **AND** tuned mean
macro-F1 >= 0.80 **AND** tuned mean breaking-change recall >= 0.85.
The bar is a filed decision (DESIGN), not a measurement. If the base model
already scores >= 80%, the entry must still show a tuned-vs-base delta to
claim improvement; a saturated base (tuned == base, delta 0) is reported
as saturation, not as a pass on a technicality. The call-site exact-match
rate is reported as a secondary diagnostic with no pass bar attached.

## Base model + revision

- Base: `mistralai/Ministral-3-8B-Instruct-2512-BF16`, Halo 1.3.0 only.
- License: Apache 2.0 (per the HF model card, verified by web search
  2026-12-07; re-confirm from the fetched checkpoint's LICENSE file at
  build start and state it in the writeup).
- Download: ungated (no token gate). No weights downloaded by this lane.
- `model_revision`: **CONFIRMED fb3313d27dd71163eb24636a1845883489b542f2**
  (training run, 2026-12-08 08:41 UTC): the box-2 checkpoint at
  `/home/ubuntu/recon8k/models/Ministral-3-8B-Instruct-2512-BF16/` was
  verified firsthand against the HF repo at that revision — config.json,
  model.safetensors.index.json and tokenizer_config.json sha256-identical
  to the files served by HF at
  `fb3313d27dd71163eb24636a1845883489b542f2`; all four safetensors shards
  hash-verified OK against the lane's model-sha256.txt. Same revision the
  #09 lane confirmed on box 1.
- License: **Apache 2.0 CONFIRMED** from the pinned revision's README.md
  (front-matter `license: apache-2.0`; §License: "licensed under the
  Apache 2.0 License"). NOTE: no LICENSE file exists in the repo at this
  revision (HF tree lists only README.md, SYSTEM_PROMPT.txt, model files)
  — the local checkpoint copy likewise has none; the README is the
  license evidence. Fetched copy: `hf-README.md` in the lane dir.
- Recipe: `ministral3-8b-sft.yaml` (LoRA r64/α128, 2 epochs, eff. batch
  16, lr 1e-4 cosine, warmup 3, max_length 1024, packing false, seed 617),
  ported from the proven ft-mistral judge recipe
  (`halo-entries-quota-scope/staging/ministral3-8b-sft.yaml`, sha256
  ca906a29…).
- Single-H100 LoRA fit: DESIGN (expected to fit — 8B model; reference:
  ft-mistral 8B LoRA fit peak 24,917 MiB MEASURED on the B200, JOUR:1031 —
  that is the judge lane's fit, NOT this model's). The build lane proves
  fit on the box first (fit probe before SFT).

## Speed (ELITE rule 7)

Training wall time, eval wall time per seed, and generation throughput
(tokens/sec) are recorded by the run, not yet run: NOT MEASURED.

## Track flag (for the PM, not this lane to rule)

ft-mistral already holds the ft-mistral judge (DONE, +35.6pp). This
candidate is also ft-mistral. The task is different (API-change
classification vs verdict judging), but the "one submission per track is
judged" reading needs the PM's ruling before filing — same open question
as the EDEN sigil/receipt allocation and candidate #9 (also ft-mistral).
Do not file until ruled.

## Scope note

The full "Self-Maintaining APIs" product (scan codebases, open PRs) is
out of scope by design — the classifier is the model-shaped core. No
existing entry classifies API changes.
