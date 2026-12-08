# Chancellor Judge, Nemotron faster/leaner — prompt compression for the SFT recipe

Track: **opt-nemotron**. Category: **data-processing**. Status:
**MEASURED ON CPU — token saving measured with the real Nemotron
tokenizer; GPU step time and memory NOT measured.**

This project is submission-ready except for the GPU numbers: the
compression is built, the token saving is measured (3 runs, all
agreeing exactly), the CPU guardrail passes on both arms, the tests
pass, and the GPU steps (fit test, epoch, step-time measurement)
are blocked on the GPU lane. Do not claim any step-time or memory
number from this entry until the GPU run has happened.

## What this is

The same Chancellor Protocol Judge, the same Nemotron base
(`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, pinned
revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`), the same
600/40/15 data, the same verdict taxonomy, the same scorer as the
ft-nemotron port — with the judge's prompt compressed so each
training example costs fewer tokens. The object is training cost,
not judge quality: a shorter equivalent prompt (redundant system
lines dropped, evidence framing compacted, every verdict label and
the reason field intact) means faster SFT steps and less padding.

The product is the same as the port's: **verifiability**. The token
numbers below are measured with the real tokenizer, filed with
hash-chained R4 v3 receipts, and reproducible from the frozen
metric in `evidence/frozen-metric.md`.

## Files

| File | Purpose |
|------|---------|
| `prompt_compress.py` | The compression: full prompt -> compressed prompt (pure Python, deterministic, fail-closed) |
| `measure_tokens.py` | Counts tokens with the real Nemotron tokenizer; writes `evidence/token-measurements.json` + receipts |
| `bench.py` | Scorer — the port's, plus a `--compressed` arm and full-content features for the guardrail |
| `dataset.py` | Task prompt + training generator — the port's, plus compressed-row builders |
| `infer.py` | Lean judge path — the port's loader/parser, plus `--compressed` and a CPU `--render-only` path |
| `nemotron-chat.jinja` | The Hub chat template verbatim at the pinned revision (copy of the port's) |
| `nemotron-sft.yaml` | The port's frozen SFT recipe (unchanged, for reference) |
| `nemotron-sft-opt.yaml` | Lean recipe: compressed data, max_length 256 (from the measured compressed max) |
| `fit/` | CPU preflight (`fit_test.py`, exit 0/2/1), H100 fit variant, GPU epoch runner |
| `run_guardrail.sh` | CPU guardrail: naive-Bayes baseline, same scorer, full vs compressed prompts |
| `receipts.py` | R4 v3 hash-chained receipts + RFC 9162 checkpoints (copy of the port's) |
| `test_compress.py`, `test_measure.py`, `test_verdict.py`, `test_receipts.py`, `test_fit.py` | CPU test suites — 29 tests, all passing |
| `data/train.jsonl` (600), `data/dev.jsonl` (40), `data/eval.jsonl` (15) | Shared splits (ft-meta entry via the port; SHAs verified identical) |
| `data/train-compressed.jsonl`, `data/dev-compressed.jsonl` | Same rows, compressed prompts, byte-identical answers |
| `data/holdout.jsonl` (40) + `data/HOLDOUT-README.md` | Independent holdout, frozen before training (copy of the port's) |
| `evidence/` | Frozen metric, token measurements (3 runs), recomputed baseline, guardrail outputs, receipts |

## Measured results (CPU, real tokenizer)

Tokenizer: `tokenizer.json` from the pinned revision, SHA-256
`623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`,
vocab 131072, downloaded with no auth. Three runs of
`measure_tokens.py`, all agreeing exactly.

| Split | Mean tokens/example | Max tokens |
|-------|--------------------|------------|
| train 600, full | 189.96 | 198 |
| train 600, compressed | 179.96 | 188 |
| dev 40, full | 190.07 | 197 |
| dev 40, compressed | 180.07 | 187 |
| eval 15, full | 178.53 | 185 |
| eval 15, compressed | 169.53 | 176 |

* **Saving: 10.00 tokens/example on train (5.26%), 6,000 tokens per
  epoch.** The saving comes entirely from the prompt (450 -> 373
  chars); the case-framing compaction ("Workflow:" -> "WF:",
  "Worker note:" -> "Note:") saves characters but nets zero tokens
  under this tokenizer — stated, not hidden.
* **Lean max_length 256** fits the measured compressed max (188
  train / 187 dev / 176 eval) with headroom. The full recipe's 1024
  is the ft-meta shape, not a measured need (full max is 198).
* **Guardrail (CPU baseline, 15-case eval): full 3/15, compressed
  3/15, 0 false accepts on both arms.** Floor was 2/15 (the port's
  case-only baseline). Compression changed no prediction. The
  baseline is a weak classifier; passing says only that compression
  did not destroy the signal it could already read.

## What is NOT measured

* **GPU SFT step time** — no GPU on this box. The entry claims a
  token saving, not a measured step-time saving.
* **GPU memory** — same. The shorter `max_length` reduces padding,
  but no memory number is claimed.
* **Judge quality after SFT on compressed prompts** — that needs the
  GPU paired eval. The CPU guardrail is a floor only.

## Run order

CPU (this box):
1. `python dataset.py --compressed` — regenerate the compressed files.
2. `python measure_tokens.py --tokenizer <path/to/tokenizer.json>` — 3 runs.
3. `bash run_guardrail.sh` — guardrail, both arms.
4. `python -m pytest test_compress.py test_measure.py test_verdict.py test_receipts.py test_fit.py -q` — 29 tests.
5. `bash fit/run_fit_test.sh` — CPU preflight (GPU step named, not run).

GPU box:
6. Memory fit test against `fit/nemotron-sft-opt-h100fit.yaml`.
7. `bash fit/run_epoch.sh` — one epoch on compressed prompts.
8. Step-time + memory measurement vs the ft-nemotron epoch, same
   hardware, same recipe shape — the numbers this entry still owes.

## Known limits

* The saving is 5.26% — modest, because the prompt is a small share
  of each example (the case text dominates). The claim is exactly
  that size; it is not dressed up as more.
* Standalone trainer (Transformers/Torch), not the competition
  launcher's container — same host-stack deviation class as the
  ft-meta entry. The epoch receipt must record the actual environment.
* Single GPU, no expert parallelism (inherited from the port).
* Receipt checkpoint is unsigned until signed locally (see receipts.py).
* `final_review: false`. This entry is not filed.
