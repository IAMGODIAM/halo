# opt-meta: data-processing +24% by fusing tokenize rejection into the map

Team lead: @IAMGODIAM

## What we did and why

Halo's text-mode data preparation tokenized each row, wrote an all-ones `attention_mask` beside every token, emitted sentinel rows for empty or non-string texts, and then ran a second filter pass over the whole dataset — materializing every token id and every mask int again — only to drop those sentinels. For a packed bake the mask is dead weight: the packer drops it unread, and the packed artifact and its digest carry `input_ids + seq_lengths` only.

We replaced the map-plus-filter pair with one batched map. It makes the identical per-text tokenizer call with the identical EOS and truncation rules, drops rejected rows inside the batch while preserving order, and omits `attention_mask` when packing. Non-packed text bakes still emit the mask, and the chat and VLM paths are untouched. Two files changed: `halo/data/pipeline/text_rows.py` and `halo/data/preprocessed/tokenization.py`.

## Method

The reference benchmark kit judged base against head on row `muse-glimmer-30b-data-processing-cpu16`: the whole pinned FineWeb-Edu sample (100,000 rows, `HuggingFaceFW/fineweb-edu`, `sample-10BT`), packed at max_length 4096 with the meta-models/Muse-Glimmer-30B tokenizer, 16 map workers on 16 pinned CPUs, 3 interleaved repeats per side plus one discarded warm-up per side, cold every launch, inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H100 PCIe node. Base commit `b33183caa566f75af85d7d9d71b53f28ac91bd47`, head commit `b97b5b5a76088c556b825be46d3127df548449c7`.

## Results

2971.6 rows/s before, 3681.6 rows/s after: gain 1.2389 (+23.9%), outside the kit's noise margin of 9.3%. Every check passed on every repeat — inputs, batch_digests, cold_launches, whole_launch — so the packed output is bit-identical; only the time changed.
The same change on muse-spark-open-data-processing-cpu16 measured gain 1.2427 (3091.8 -> 3842.2 rows/s), all checks passed.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-data-processing-cpu16 --base b33183caa566f75af85d7d9d71b53f28ac91bd47
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

## Third-party materials

FineWeb-Edu sample and the meta-models/Muse-Glimmer-30B tokenizer, both fetched by the kit at pinned revisions. No other third-party code; the change is ours.

## Platforms used

Lambda Cloud: one H100 PCIe instance for the measurement runs (about 1.5 hours). No partner platform was used for the submission itself, so no best-use track is entered.
