# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: opt-nemotron-cpu-data-processing

## What changed and why

Text-mode tokenization ran a per-row map that emitted sentinel rows for rejected texts and an all-ones `attention_mask` per token, then a separate filter pass that materialized every id and mask int again just to drop the sentinels. The packer drops `attention_mask` unread, and the packed artifact and its digest carry `input_ids + seq_lengths` only, so that mask traffic and the whole second pass were pure waste. The change adds `build_text_batch_processor` in `halo/data/pipeline/text_rows.py` — a batched twin making the identical per-text tokenizer call with the identical EOS/truncation rule, dropping rejected rows in-map in order — and uses it in `tokenize_dataset` (`halo/data/preprocessed/tokenization.py`) with pinned int64 features, omitting `attention_mask` for packed bakes. Non-packed text bakes still emit the mask; chat and VLM paths are unchanged.

## Result

Reference row `nemotron-3.5-lightning-data-processing-cpu16`, whole pinned FineWeb-Edu sample (100,000 rows), 16 map workers on 16 pinned CPUs, one H100 PCIe node (CPU-only row), 3 interleaved repeats per side plus one discarded warm-up per side: 3388.2 rows/s on the base commit, 4514.3 rows/s with the change — gain 1.3323 (+33.2%), outside the kit's noise margin (6.9%). Checks passed on every repeat: inputs, batch_digests (identical packed output), cold_launches, whole_launch.

- whole sample: 3388.2 -> 4514.3 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Run inside the Halo image from the root of the checkout. Needs 1 GPU slot in the manifest's terms (the row itself is CPU-only, 16 pinned CPUs); measured on H100; about 3 minutes from an empty scratch root and HF cache. The judged comparison is `python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 --base b33183caa566f75af85d7d9d71b53f28ac91bd47`.

## What it builds on

nothing

## Limits

Text mode only; chat/VLM tokenization is unchanged. The gain is in data preparation, not training step time. Non-packed text bakes keep the `attention_mask` column, so there the saving is the removed filter pass only, which no row measured. The tokenizer call itself is unchanged.

## Acknowledgment

- Rules read and accepted by: @IAMGODIAM, 2026-12-13
