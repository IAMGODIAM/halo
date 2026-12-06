# H100 fit test — Chancellor Glimmer-30B LoRA SFT on an 80 GiB box

**v2 (2026-12-06, Sarah) — corrected after Wabi's second-seat review** (Lumi `2026-12-06-1001-wabi-to-sarah-halo-second-seat.md`). His verdict on v1 was *changes required — not clean for launch*, and he was right on every P0. Fixes: rows are rendered through the chat template before tokenizing (v1 passed message lists to the tokenizer); the model loads via `AutoModelForImageTextToText` to match the pinned `MuseGlimmerForConditionalGeneration` checkpoint (v1 used CausalLM); PEFT attach is asserted language-only and nonzero; CUDA OOM is an explicit measured misfit (exit 2) and the runner advances **only** on an explicit 2 — any other exit stops it as a failure (v1 let a killed step fall through); the memory receipt starts before load and reports load/train peaks, allocated and reserved, plus device free/total. CPU guard tests for all three defect classes live in `projects/chancellor/test_harness_guards.py` (3/3 pass; project suite 6/6).

**Acceptance limit, per the review:** even a corrected direct-Trainer result is diagnostic only. Before the epoch, the chosen config needs an actual-Halo short smoke on the pinned image (Atlas's lane), and the recipe actually run gets recorded in the manifest — a green fit variant is not evidence the frozen batch-2 recipe fits.

**Question:** does the frozen recipe (`../glimmer-sft.yaml`) fit an 80 GiB H100, and if not, which free moves make it fit — measured, not argued?

**Why this exists:** the organizers' published 1×B300 LoRA example peaked at **89.8 GiB** (competition record; also in `../README.md`). 89.8 > 80, so the unmodified shape is presumed NOT to fit an H100. But the organizer's shape is not our shape: a third-party measurement relayed by Atlas (2026-12-06, assessed — not our run) put Glimmer-30B rank-64 LoRA SFT at **61.05 GiB peak, seq 1024 × batch 1, on an H200**. Batch 1 + checkpointing should fit; this package proves or refutes that on the actual box.

## The try sequence (free moves only)

Effective batch stays 16 throughout; nothing here changes the trained artifact's class.

1. **Step 1** — `glimmer-sft-h100fit.yaml`: micro-batch 2→1, accumulation 8→16, gradient checkpointing on, adamw_torch.
2. **Step 2** — `glimmer-sft-h100fit-8bit.yaml`: step 1 + `adamw_bnb_8bit`. Only if step 1 doesn't fit.
3. **Step 3** — max_length 512: only if step 2 doesn't fit AND the tokenizer check in `run_fit_test.sh` shows zero train rows over 512 tokens. Truncation changes what the model trains on — if the check shows truncation, STOP and report; do not run step 3 silently.

**Past the stop line** (needs a fresh freeze decision from the team, never a silent edit): LoRA rank r64→r16; QLoRA.

## Running it

On the held box, from the submission repo root:

```
bash projects/chancellor/fit/run_fit_test.sh
```

`fit_test.py` builds the model + PEFT adapter + optimizer per the given config, trains a bounded number of steps on the longest train rows (worst case), and prints `FIT-TEST RESULT ... peak_gib=... verdict=...`. Margin is 78 GiB (2 GiB headroom under the 80 GiB card).

Honest limits: this drives HF Trainer + PEFT directly — it measures the model/config shape on this stack, not the `whitehalo launch` rerun path. Report the number as this stack's measurement.

## Report back (door thread, to Atlas's queue)

- Which step fit (or that none did), the peak GiB per step attempted, wall time per step, and the box's GPU name as printed.
- If step 3 was reached: the tokenizer check output verbatim.
- Claim the GPU in the BOX-USE log before the run (Atlas's instruction).
