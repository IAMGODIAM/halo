# WeedID — ft-gemma writeup

**Track:** ft-gemma. **Team lead:** @IAMGODIAM.
**Base model:** google/gemma-3-4b-it (Gemma Terms of Use), revision
093f9f388b31de276ce2de164bdc2081324b9767.
**Status:** MEASURED, Chancellor PASS + Chamberlain PASS. Draft filing (final_review false);
do NOT flip in this run — the X post is a separate step after the artifacts are pushed,
and the flip follows the verified post.

## What we did and why

We post-trained Gemma-3-4b-it with a LoRA SFT recipe in Halo so it identifies invasive
weed species from field photographs: given one image, it returns one of nine species
names (Chinee apple, Lantana, Parkinsonia, Parthenium, Prickly acacia, Rubber vine,
Siam weed, Snake weed, or Negative). The base model is nearly blind on this task —
9.55% top-1 accuracy, and it never once identifies Parkinsonia or Snake weed (0.000
on both) and almost never says Negative (20/1,822). The tuned model fixes all three:
mean top-1 accuracy 0.9144 across three fixed seeds, a +81.88 percentage-point delta
over the measured base.

Why: invasive weeds cost agriculture and rangeland real money, and a field identifier
that cannot see two of the nine species — or that cannot say "this is not a weed" —
is not a tool, it is a liability. A vision-language model that already knows how to
look, taught to name what it sees, is the cheapest way to put an expert in every
pocket.

## Method

- **Recipe:** `projects/weedid/weedid-sft-seed617.yaml`, a Halo SFT config. LoRA r16 /
  alpha 32, target modules the language-model attention and MLP projections
  (`self_attn.(q_proj|k_proj|v_proj|o_proj)` and `mlp.(gate_proj|up_proj|down_proj)`),
  dropout 0.0, task type CAUSAL_LM, PEFT 0.22.0. Trained via the Halo launcher
  (Halo 1.3.0) on box 2; checkpoint-832 is the submittable artifact on all three
  seeds (617, 618, 619). Training used the train split only — never eval.
- **Data:** the SFT training set is NOT preserved (see caveat 4 below): its file
  (`weedid-sft-train.parquet`, 14,002 rows, recorded SHA256
  `58aacc147ffb649b98215e50402f332d5120922c03712e06a6cea6132dcd365b`) was built
  on box 2 and is gone with that box's termination — the box-2 preservation
  copied only the three adapter files. The frozen eval split `eval.parquet`
  (3,507 rows, SHA256
  `ce6903c4a3a0e289008161a8e2aa2f3d26bea8a0876c4abad98eae6163e78d4d`) IS
  preserved and public at `IAmGodIAm/weedid-sft`, together with a README
  stating the train-file gap plainly. The eval is a fixed 3,507-image split
  across the nine classes; the harness renders each image through the Gemma-3
  chat template and scores a case-insensitive exact match against the nine
  species names.
- **Eval:** paired base-vs-adapter, same prompts, decoding (greedy, temp 0,
  max_new_tokens 16) and backend, seeds 617/618/619, N=3,507 per seed.
  Harness v3 (`eval_weedid_v3.py`, SHA256
  `053b39f45758bc7066b7dbbecebc96dde7dd2e586e273b393a054329a72a796b`), driver
  `weedid-eval-run.sh`. Unparseable output (no species name matched) counts as
  incorrect.
- **Verification:** Chancellor PASS (fresh recount written from scratch, stdlib
  only, no shared code with the harness scorer — CHANCELLOR-RECOUNT-ALL-MATCH,
  exit 0, all 4 runs; adapter SHAs recomputed on the box). Chamberlain PASS
  (independent re-run on box 1 GPU 7, v3 harness, tuned only, new output dir
  `scores-chamberlain/`; tuned 0.9145 / 0.9139 / 0.9147 — identical to the eval
  lane on every scored number; score JSONs scored-identical, differing only in
  wall-clock timing fields; recount re-run against the Chamberlain JSONs
  ALL-MATCH, exit 0).

## Results

MEASURED on 1x B200 (halo-grpo-b200-01, GPU 7), seeds 617/618/619, N=3,507 per seed:

| run | top-1 accuracy | correct / N |
|---|---|---|
| base | 0.0955 | 335 / 3,507 |
| tuned seed 617 | 0.9145 | 3,207 / 3,507 |
| tuned seed 618 | 0.9139 | 3,205 / 3,507 |
| tuned seed 619 | 0.9147 | 3,208 / 3,507 |
| **mean tuned** | **0.9144** | — |
| **delta vs base** | **+81.88 pp** | — |

Per-class accuracy (tuned, mean over seeds): Chinee apple 0.795, Lantana 0.907,
Parkinsonia 0.919, Parthenium 0.862, Prickly acacia 0.909, Rubber vine 0.903,
Siam weed 0.926, Snake weed 0.815, Negative 0.947. Base per-class: Chinee apple
0.327, Lantana 0.085, Parkinsonia 0.000, Parthenium 0.180, Prickly acacia 0.282,
Rubber vine 0.356, Siam weed 0.251, Snake weed 0.000, Negative 0.011. Unparseable
outputs (pred=None): base 10, tuned 0 on all seeds. Seed spread is tiny
(0.9139–0.9147, 0.08 pp) — the three seeds agree.

Frozen bar met with margin on both legs: mean tuned accuracy 0.9144 (>= 0.80,
+11.44 pp) and delta vs measured base +81.88 pp (>= 10 pp, +71.88 pp).

Caveats, stated plainly (none changes the verdict): (1) THE `adapter_config.json`
IS RECONSTRUCTED, NOT BYTE-IDENTICAL TO THE ORIGINAL. The box-2 preservation
copied only the three `adapter_model.safetensors` files to box 1, not the
`adapter_config.json` files; the originals were on box 2 only and are gone with
its termination. The config was rebuilt from the frozen SFT recipe
(`weedid-sft-seed617.yaml`: r=16, lora_alpha=32, target-modules regex,
CAUSAL_LM, dropout 0.0) with PEFT 0.22.0 on box 1 and placed in all three
checkpoint dirs. Its SHA256 is
`49e62e3e32ef541a804518ef7769f43b43ce94d869ba8dbbeafc164bd9c10cf6` (1,192 B);
the original recorded SHA was
`be4c84837dd73d7dc4a4056c652aee33692ad47f1fc936970f419a8f51b2e512`. Variations
tried (dropout 0.05 / 0.1, use_rslora, gaussian init) did not match — the
difference is most likely PEFT version / metadata fields, not functional
parameters. Functional correctness is confirmed by the eval itself: all three
adapters loaded and scored ~0.914, and again in the independent Chamberlain
re-run. Do NOT claim the reconstructed file is byte-identical to the original.
(2) THE SFT RECEIPT IS RETROSPECTIVE. SFT ran on box 2; no training log
survives on box 1. The audit-log `sft` stage records that the adapters exist
on box 1, load, and score 0.914 — not a re-run of SFT. The adapters' weights
are SHA-verified; the training itself is not re-verified. (3) SECONDARY METRIC
NOT MEASURED. Weed-vs-crop binary accuracy on Plant Seedlings (N=795) was not
measured; the frozen bar does not depend on it. (4) SFT TRAIN FILE NOT PRESERVED.
The train file (`weedid-sft-train.parquet`, 14,002 rows, recorded
SHA256 `58aacc147ffb649b98215e50402f332d5120922c03712e06a6cea6132dcd365b`) was
built on box 2 and is gone with that box's termination; no copy was located on
box 1 or in the workspace. The dataset repo `IAmGodIAm/weedid-sft` therefore
publishes the frozen eval split only (`eval.parquet`, 3,507 rows), with the gap
stated plainly in its README. The training data itself cannot be re-published
from any surviving copy.

## How to reproduce

```bash
# Evaluate base vs adapter, 3 seeds (needs staged base + adapter checkpoints)
bash projects/weedid/weedid-eval-run.sh
```

Eval: base 1,521 s; tuned 571–625 s per seed on 1x B200. Training: Halo 1.3.0
SFT via `weedid-sft-seed617.yaml` (box 2; no training log survives). The
adapters are public on Hugging Face at `IAmGodIAm/weedid-gemma-3-4b-lora`
(three seed dirs, checkpoint-832 each); the frozen eval split is public at
`IAmGodIAm/weedid-sft` (`eval.parquet` only — the SFT train file is not
preserved, see caveat 4).

## Third-party materials

- White Circle Halo, competition branch (Apache-2.0):
  https://github.com/whitecircle/halo/tree/competition.
- Base model google/gemma-3-4b-it (Gemma Terms of Use), revision
  093f9f388b31de276ce2de164bdc2081324b9767.
- Eval images: frozen 3,507-row split (`eval.parquet`, SHA256 above).

## Team

Team lead: @IAMGODIAM. Coding agents: Muse (Muse Spark 1.3).

## Platforms used

- Lambda Cloud B200 (halo-grpo-b200-01, 8x B200, us-east-1): eval + verification,
  1 GPU (GPU 7). SFT ran on halo-grpo-b200-02 (terminated 2026-12-08 ~08:28 EST
  after preservation). No partner platform was used for this entry
  (no partner_tracks).
- $0 new spend for this entry (boxes already provisioned and running).

## Limits

The SFT receipt is retrospective (see caveat 2 above) — the training run itself
is not re-verified, only its artifacts (SHA-verified adapters that load and
score 0.914 on the frozen eval, confirmed by two independent lanes). The
secondary weed-vs-crop binary metric (N=795) is NOT MEASURED. Chinee apple is
the weakest tuned class (~0.795), mostly confused with Negative. The
`adapter_config.json` is reconstructed (see caveat 1 above). The SFT train file
is NOT preserved (see caveat 4 above) — the dataset repo publishes the frozen
eval split only.
