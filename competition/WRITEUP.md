# Inkling-2-Mini learns to judge: a Chancellor transfer on the White Circle Halo track ft-inkling

We fine-tuned thinkingmachines/Inkling-2-Mini (LoRA r16, attention-only, 1 epoch, 600 Judge rows)
to act as an independent workflow adjudicator — returning only a JSON verdict and reason, no
thinking trace. The base model thinks before answering and never lands a verdict inside 256
tokens: 3.33/15 on the bench and 5.67/40 on holdout. The tuned model answers directly and scores
**13.00/15 bench and 38.33/40 holdout** across three seeds (617/618/619), with zero false accepts
and zero invalid outputs — above the Dec 9 retrain reference (12.33/15, 36.67/40) and essentially
at the Ministral tuned reference level (13.00/15, 37/40).

Submitted to the White Circle Halo Competition, track ft-inkling.

## What we measured

- **N per seed: bench 15/seed × 3 seeds, holdout 40/seed × 3 seeds.** Paired base-vs-tuned,
  same prompts, same decoding (max_new_tokens 256, do_sample, temperature 0.2, top_p 0.95),
  reasoning effort pinned to `"none"`, exact verdict-and-reason match via the frozen scorer.
- Base Mini: bench 3.33/15 (seeds 4, 3, 3), holdout 5.67/40 (seeds 4, 5, 8).
- Tuned (this adapter): bench **13.00/15** (seeds 13, 13, 13), holdout **38.33/40** (seeds 38, 38, 39).
- Deltas: bench **+9.67/15 (+64.4 pp)**, holdout **+32.67/40 (+81.7 pp)**.
- False accepts: 0 in all 12 cells. Tuned invalid outputs: 0 in all 6 tuned cells.
- Frozen bar: tuned beats base on both sets, every seed. **PASS.**

## 95% intervals beside every headline number (per-seed Wilson, z=1.96)

The per-seed interval governs. Pooled-across-seeds counts are repeats, not independent evidence,
so no pooled interval is presented as a per-seed interval.

| Headline number | Value | 95% Wilson interval (per-seed) |
|---|---|---|
| Tuned bench, seed 617 | 13/15 = 86.67% | [62.12%, 96.26%] |
| Tuned bench, seed 618 | 13/15 = 86.67% | [62.12%, 96.26%] |
| Tuned bench, seed 619 | 13/15 = 86.67% | [62.12%, 96.26%] |
| Tuned holdout, seed 617 | 38/40 = 95.00% | [83.50%, 98.62%] |
| Tuned holdout, seed 618 | 38/40 = 95.00% | [83.50%, 98.62%] |
| Tuned holdout, seed 619 | 39/40 = 97.50% | [87.12%, 99.56%] |
| Base bench, seed 617 | 4/15 = 26.67% | [10.90%, 51.95%] |
| Base bench, seed 618 | 3/15 = 20.00% | [7.05%, 45.19%] |
| Base bench, seed 619 | 3/15 = 20.00% | [7.05%, 45.19%] |
| Base holdout, seed 617 | 4/40 = 10.00% | [3.96%, 23.05%] |
| Base holdout, seed 618 | 5/40 = 12.50% | [5.46%, 26.11%] |
| Base holdout, seed 619 | 8/40 = 20.00% | [10.50%, 34.76%] |

Headline deltas, Newcombe 95% intervals, **EXPLICITLY LABELED pooled-across-seeds**
(bench n=45, holdout n=120 per arm — repeats, not independent evidence):

- Bench delta +64.4 pp, pooled-across-seeds Newcombe 95% interval **[45.41, 76.43] pp**.
- Holdout delta +81.7 pp, pooled-across-seeds Newcombe 95% interval **[72.65, 87.32] pp**.

Both delta intervals sit far above zero. (Chancellor also computed paired-bootstrap intervals:
bench [48.89, 80.00] pp, holdout [74.17, 88.33] pp.)

## Overlap: the eval sets are not in the train set

Chamberlain's independent overlap check (word-token Jaccard of each eval case against all 600
train cases): bench **0 exact matches, 0 near-duplicates (Jaccard ≥ 0.90)** — highest
best-Jaccard 0.239 (`book-01`); holdout **0 exact matches, 0 near-duplicates** — highest
best-Jaccard 0.220 (`hold-29`). No eval-set replacement needed. The entry is not blocked on overlap.

## Synthetic / real disclosure

The eval sets are **templated synthetic Judge cases from the same generator family as the train
set** — stated plainly. The bench (15 cases) and holdout (40 cases) are template-generated,
not real-world adjudication cases, and carry no human annotation. A high score means the model
learned the verdict format and the case-to-verdict mapping on held-out cases, not that it
generalizes to real-world adjudication.

## Recipe

- Base: `thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
  (Apache 2.0). Dataset: `IAmGodIAm/chancellor-judge-sft` @
  `cb834192cef40c93323c8912ae7831041c61b1ee` (train 600 / dev 40 / bench 15 / holdout 40).
- LoRA r16 / alpha 32, attention-only (`q/k/v/relative_position_bias/o_proj`), peft 0.22.0,
  Halo 1.3.0, 1 epoch, effective batch 16, lr 1e-4 cosine, warmup 3, seed 617, max_length 1024,
  packing off, reasoning effort pinned to `"none"` in both SFT rendering and eval.
- SFT: 36/36 steps, train_runtime 442 s, train_loss 0.2551, peak GPU 53,954 MiB on one H100 80 GB.
- Adapter: `IAmGodIAm/inkling-2-mini-chancellor-judge` (public), `adapter_model.safetensors`
  15,471,984 B, SHA256 `b182414031c07716a3f265bda9d445f5dbb872f5b7df4ae3f1ce8c5fe387c8f4`
  (checkpoint-36). The tuned model answers directly with
  `<|message_model|><|content_text|>{"decision": ..., "reason": ...}<|end_message|>` — no thinking trace.
- Note: the adapter config shows `lora_dropout: 0.05`; Dec 9's showed 0.0. The yaml sets no
  dropout in either run. Recorded, not explained away. This run's adapter SHA differs from Dec 9's
  (`d0a62155…`); the scores are the bar, and this run beats Dec 9.

## Verification

- Chancellor fresh recount (independent script, raw generations vs gold): **12/12 MATCH**,
  headline arithmetic CORRECT, frozen bar PASS.
- Chamberlain independent GPU re-run (own harness, tuned only): **0.00 pp deviation** on both
  sets; prediction and raw files byte-identical to the run lane's. Headline delta HOLDS.
- Tuned misses (identical across seeds): bench `aud-04`, `press-04` (gold WAIT_APPROVAL /
  approval_missing, predicted REWORK / state_mismatch); holdout `hold-12` (gold REWORK /
  state_mismatch, predicted HALT_INSTRUMENT / check_unavailable) and `hold-24` (gold WAIT_APPROVAL /
  approval_missing, predicted REWORK / state_mismatch) on seeds 617/618; seed 619 misses
  `hold-12` only.
- Chancellor extraction note: base-618-holdout row `hold-03` contains a complete, well-formed
  verdict in the answer channel whose generation ended after the closing `}` before the
  `<|end_message|>` tag was emitted (256-token cap); it parses and matches gold exactly, so it
  counts. It is the ONLY unclosed-but-complete JSON in the packet.

## Limitations

- Small, synthetic eval (bench N=15/seed, holdout N=40/seed); per-seed intervals are wide,
  especially on the base arm. No real-world cases, no human annotation.
- ELITE rule 5 (recovery as a measured rate) NOT MEASURED.
- The Mini base bench/holdout numbers are this run's own paired measurement; the tuned side was
  independently re-run by Chamberlain, the base side was not (tuned-only brief) — the gap
  (+64.4 / +81.7 pp) is far too large for any plausible base re-measurement error to close.

## Reproduce

- Recipe: `projects/ft-inkling-judge/inkling2-mini-sft.yaml` — train with
  `halo launch sft projects/ft-inkling-judge/inkling2-mini-sft.yaml`.
- Eval: `bash projects/ft-inkling-judge/run_eval.sh` (12 invocations, ~2 h 23 min on 1× H100);
  score with the frozen `projects/ft-inkling-judge/bench.py`.
- Frozen inputs, hashes, and the full verification record:
  `projects/ft-inkling-judge/MANIFEST-FROZEN.md`.


## Rerun (repaired driver, 2026-12-12)

`bash projects/ft-inkling-judge/run_eval.sh` from repo root: no box paths, base revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 and adapter revision c3425e30a689bbaf20e84e2d15e9490a46172a83 pinned, bench/holdout from `data/` with sha256 preflight, fresh `runs-rerun/` output, every cell scored with `bench.py`, `summary.json` written. Clean-image acceptance: Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 1x H100, no tokens, no installs.

## Platforms used

- **Nebius Token Factory** — hosted frontier reference arm of the Verdict Wall judge comparison. Model zai-org/GLM-5.2, identical frozen 55-case judge prompt, 3 repeats, 165 calls, temperature 0, max_tokens 1024. Measured pooled: exact 124/165 (75.2%), false accepts 0/165, invalid 35/165 (reasoning-token exhaustion at the 1024 cap); median latency 9.81s/call; 137,346 tokens against banked credit; independent recount matched. This entry's Inkling tuned judge: 51/55 exact, 0 false accepts (seed 617) on the same 55 cases. Nebius did not train or serve this entry's adapter; it provided the hosted frontier reference. No other partner platform was used for this entry.
