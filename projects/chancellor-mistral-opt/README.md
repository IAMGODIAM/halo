# Chancellor Judge, Ministral prompt compression — faster/leaner SFT

Track: **opt-mistral**. Status: **CPU-MEASURED — token counts measured
with the real Ministral tokenizer; GPU step time and memory NOT
measured, judge quality NOT measured.**
This project is submission-ready except for the GPU numbers: the
compression is built, the token saving is measured on all 600 train
rows, the guardrail passes, the tests pass, and the GPU steps (fit
probe, epoch, paired eval) are blocked on the GPU lane. Do not claim
any step-time, memory, or judge-quality number from this entry until
the paired eval has run.

## What this is

A data-processing optimization (`data-processing` category) for the
Chancellor Judge SFT recipe on Mistral Ministral 3 8B Instruct
(`mistralai/Ministral-3-8B-Instruct-2512`, pinned revision
`d2ff65a33fc5f72d77a65a2bc366feefd44ca320`). Same task, same data,
same verdict taxonomy, same scorer as the ft-meta entry and the
ft-nemotron port — a different track: instead of training a judge,
this entry makes training the judge cheaper, by compressing the
prompt each training example carries.

## The finding, in one paragraph

A rendered Ministral training example is 716 tokens on average —
and 538 of those tokens (75%) are the chat template's default system
prompt: Le Chat boilerplate about web browsing, multi-modal input,
tool calling, and date handling, injected automatically whenever no
system message is passed, with the current date stamped into it
(volatile). The judge has no tools, no browsing, and no images, so
that prompt is pure overhead. The optimization has two parts:
(1) compress the judge's user prompt (shorter instruction, compacted
evidence framing — all five verdict labels and all five reason
strings survive verbatim, the assistant verdict JSON is
byte-identical), and (2) replace the default system prompt with one
judge line, 12 tokens. Measured with the real Ministral (Tekken)
tokenizer on all 600 train rows, rendered through the pinned
template: **715.96 -> 177.96 mean tokens per example (-538.00,
-75.1%), max seq len 724 -> 186.** The user-turn compression alone
is 715.96 -> 703.96 (-12.00, -1.7%); the system-prompt replacement
is the bulk of the saving, and the entry says so instead of hiding
it behind the headline.

## Files

| File | Purpose |
|------|---------|
| `prompt_compress.py` | The compression (pure Python, deterministic) |
| `measure_tokens.py` | Token measurement, all three arms, real tokenizer |
| `ministral_render.py` | Pinned-template rendering (jinja2, date pinned 2026-12-08) |
| `ministral-chat.jinja` | The repo chat template verbatim at the pinned revision |
| `ministral-system-prompt.txt` | The repo system prompt, dates frozen 2026-12-08 |
| `ministral-sft.yaml` | Base recipe (full prompts, pinned system prompt, max_length 1024) |
| `ministral-sft-opt.yaml` | Lean recipe (compressed prompts, minimal system prompt, max_length 256) |
| `bench.py`, `dataset.py` | Scorer + generator, reused verbatim from the ft-meta entry |
| `infer.py` | Lean judge path (GPU run + `--dry-run` CPU render check) |
| `guardrail.py`, `run_guardrail.sh` | CPU naive-Bayes guardrail, full vs compressed |
| `fit/fit_test.py`, `fit/run_fit_test.sh` | CPU preflight for the opt recipe |
| `receipts.py` | R4 v3 hash-chained receipts |
| `test_prompt_compress.py`, `test_ministral.py` | CPU test suites |
| `test_receipts.py`, `test_project.py` | Receipt chain + scorer/policy tests (from the port) |
| `data/train.jsonl` (600), `data/dev.jsonl` (40), `data/eval.jsonl` (15) | Shared splits (ft-meta entry) |
| `data/holdout.jsonl` (40) + `data/HOLDOUT-README.md` | Independent holdout, frozen 2026-12-07, copied unchanged |
| `evidence/` | Frozen metric, token measurements, guardrail, receipts, checkpoint |

## Measured results (CPU, real tokenizer)

Mean tokens per rendered example / max seq len, train (600):

| Arm | Mean | Max | Saving vs full |
|-----|------|-----|----------------|
| full (base recipe) | 715.96 | 724 | — |
| compressed (user turn only) | 703.96 | 712 | -12.00 (-1.7%) |
| lean (opt recipe) | 177.96 | 186 | -538.00 (-75.1%) |

Dev (40): full 716.08 -> lean 178.07. Eval (15): full 704.53 ->
lean 177.53. User prompt alone (no system, no answer): 152.77 ->
140.77 (-12.00, -7.9%). Three runs of `measure_tokens.py` agree
exactly (the tokenizer is deterministic; all three runs are recorded
in `evidence/token-measurements.json`). Render cross-check:
mistral-common 1.13.1 `encode_chat_completion` agrees with the
pinned-template render on 3 generation prompts, 0 mismatches.

CPU guardrail (naive-Bayes baseline, 15-case eval): full 2/15,
compressed 2/15, floor 2/15 — passed. The guardrail covers ONLY the
user-turn compression; the baseline never sees the system prompt.

## Known limits — stated plainly

* **GPU step time and peak memory are NOT measured.** Fewer tokens
  per example and a 4x shorter max_length (1024 -> 256) imply faster
  SFT steps and less memory, but the numbers need the GPU lane.
  Nothing in this entry claims them.
* **Judge quality of the minimal-system-prompt model is NOT
  measured.** The CPU guardrail cannot see the system prompt. Whether
  a Ministral model trained with the minimal system prompt judges as
  well as one trained with the default system prompt is the GPU
  paired eval's job. The entry claims a measured token saving, not
  measured judge quality, for the system change.
* The instruction rewrite itself saves ~1 token: the five verdict
  labels and five reason strings, which must survive verbatim,
  dominate the instruction. The honest decomposition is in
  `evidence/token-measurements.json` and `evidence/frozen-metric.md`.
* 15-case eval is a pilot; the 40-case holdout is the real test for
  quality, and both are small.
* `final_review: false`. This entry is not filed.

## Run order

1. `python -m pytest test_prompt_compress.py test_ministral.py test_receipts.py test_project.py -q` — 27 tests, CPU only.
2. `python measure_tokens.py --runs 3 --cross-check` — token measurement + receipts (needs the tokenizer file; see the script header).
3. `bash run_guardrail.sh` — guardrail, exit 0 = passed.
4. `bash fit/run_fit_test.sh` — opt-recipe preflight, exit 0 = passes.
5. GPU lane: fit probe, epoch (base, then opt), paired eval — NOT run here.
