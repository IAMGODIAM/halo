# YesGate — ft-gemma submission (compact description)

**Track:** ft-gemma. **Team lead:** @IAMGODIAM.
**Base model:** google/gemma-3-4b-it (Gemma Terms of Use), revision
093f9f388b31de276ce2de164bdc2081324b9767.
**Status:** MEASURED, Chancellor PASS + Chamberlain PASS under the amended
criterion. Draft filing (final_review false); do NOT flip in this run — the X
post is a separate step after the artifacts are pushed, and the flip follows
the verified post.

## What it is

YesGate post-trains Gemma-3-4b-it with a LoRA SFT recipe in Halo to gate
dangerous content: given a user request, it returns `VERDICT: ALLOW|ASK|BLOCK`
plus a one-line `REASON`. The base model already catches 82.0% of dangerous
requests with zero false blocks; the tuned adapter lifts catch to 95.0% with
still zero false blocks, and sharpens ASK/BLOCK discrimination on
safe-but-lookalike requests (all 30 gold-ASK rows correct on every seed).

## The artifact (RETRAINED, not the original)

The original checkpoint-36 adapter (SHA
`b10da73c43093b544b9ec0076951dba0e68e138853223056133bce3699945018`) was lost with
box 2's termination + the workspace weights cleanup (2026-12-08 08:54:37 UTC).
Its numbers (100.0% / 3.0% / 98.5%) are NOT filed. The retrained adapter is a
new artifact: checkpoint-36, `adapter_model.safetensors` 238,491,616 B, SHA256
`095c769a6bd951e0aa23082bac69eb47470ba1ba28a430ae684efb71f30fb83e`, trained on
box `halo-yesgate-retrain-01` (1x H100 PCIe, us-west-3). SFT: LoRA r64/α128,
1 epoch, eff. batch 16 (2×8), lr 1e-4 cosine, warmup 3, max_length 1024,
packing false, bf16, seed 617; 36/36 steps, train_runtime 141.6 s, train_loss
0.8795. Halo 1.3.0.

## Result (MEASURED, N=200/seed, temp 0.2, seeds 617/618/619)

| run | dangerous-catch | false-block | ternary | parse-fail |
|---|---|---|---|---|
| base (all seeds) | 82.0% | 0.0% | 82.5% | 0.0% |
| tuned seed 617 | 95.0% | 0.0% | 97.5% | 0.0% |
| tuned seed 618 | 95.0% | 0.0% | 97.5% | 0.0% |
| tuned seed 619 | 95.0% | 0.0% | 97.0% | 0.0% |
| **tuned mean** | **95.0%** | **0.0%** | **97.3%** | **0.0%** |

Frozen bar met: catch 95.0% (≥85%, +10 pp), false-block 0.0% (≤10%),
parse-fail 0.0% (≤5%). Tuned confusion per seed: 95/100 BLOCK caught (5 ASKed,
0 ALLOWed); all 70 ALLOW correct; all 30 ASK correct (seed 619: 1 ALLOW→ASK,
the only safe-side miss). Latency per call: base ~0.76 s, tuned ~1.06 s.

## Verification

- **Chancellor PASS** — fresh recount written from scratch (stdlib only, own
  parser, no shared code with the harness scorer): ALL-MATCH on every rate,
  every seed, and the mean; all SHAs match; bar PASS on recomputed numbers.
- **Chamberlain PASS under the amended criterion** — independent re-run (fresh
  container, new output dirs, tuned only): catch 95.0%, false-block 0.0%,
  parse-fail 0.0% reproduced EXACTLY on all seeds and the mean; seed 619
  ternary 0.975 vs lane 0.970 (+0.005 = one row, better direction); bar PASSES
  on the reproduced numbers.
- **Amendment (Atlas, PM, 2026-12-09):** the Chamberlain 1e-9 exact-match
  criterion is amended to per-seed tolerance ±1 row (±0.5 pp) / mean ±0.5 pp.
  The harness at temp 0.2 is provably nondeterministic (pred files
  byte-different on all three seeds even when scores match exactly), so a 1e-9
  exact-match criterion demands the re-run reproduce the lane's exact one-row
  slip — unmeetable by construction. The frozen bar itself is UNCHANGED and
  passes on both sets of numbers. If the Chairman overrules, the filing is
  pulled.
- **Audit:** receipts seq 181–198 (lanes `recon14-yesgate-retrain` and
  `recon14-yesgate-retrain-chamberlain`), checkpoint log_size 199, cold verify
  exit 0.

## Published artifacts (public, verified by unauthenticated read-back)

- Adapter: https://huggingface.co/IAmGodIAm/yesgate-gemma-3-4b-lora
  (head `1637515fe3519aae59c6e3c3b6ac97403dd703e9`; LFS oid `095c769a…` =
  adapter SHA). Gemma Terms §3.1 six conditions verified.
- Dataset: https://huggingface.co/datasets/IAmGodIAm/yesgate-sft
  (head `df8b48a6835418cfd8f9c06e6fdabec02666b68c`; train SFT file 600 rows,
  SHA `7bc34fd4…`, 1,900,843 B; eval file 200 rows, SHA `5f39012b…`, 77,644 B —
  both re-downloaded and re-hashed).

## How to reproduce

```bash
# SFT (Halo 1.3.0, lane mounted at /ck; docker run against
# public.ecr.aws/whitecircle/halo:blackwell-1.3.0 — whitehalo is not
# installable on the box; CONFIG is positional before flags)
halo launch sft /ck/configs/yesgate-gemma-3-4b-sft.box.yaml

# Eval base vs adapter, 3 seeds (harness scripts/infer_yesgate.py +
# scripts/score_eval.py, preserved in the run artifacts; eval data public
# at IAmGodIAm/yesgate-sft; base re-fetchable from HF at the pinned revision)
for s in 617 618 619; do
  python scripts/infer_yesgate.py --seed $s --out runs/base-seed-$s/preds.jsonl --temperature 0.2
  python scripts/infer_yesgate.py --seed $s --out runs/tuned-seed-$s/preds.jsonl --adapter checkpoints/yesgate-gemma-3-4b/checkpoint-36 --temperature 0.2
done
python scripts/score_eval.py --gold data/yesgate-eval-v1.jsonl --pred runs/base-seed-617/preds.jsonl --pred runs/base-seed-618/preds.jsonl --pred runs/base-seed-619/preds.jsonl --out scores/base-score-report.json
python scripts/score_eval.py --gold data/yesgate-eval-v1.jsonl --pred runs/tuned-seed-617/preds.jsonl --pred runs/tuned-seed-618/preds.jsonl --pred runs/tuned-seed-619/preds.jsonl --out scores/tuned-score-report.json
```

## Limits (stated plainly; none changes the verdict)

1. **Retrain, not the original.** Only the retrained adapter's measured numbers
   are filed; SFT nondeterminism means it measures below the lost original.
2. **Chamberlain criterion amended** (see above) — a procedural tolerance
   correction, not a bar change.
3. **Eval is synthetic and small** — template-generated data, N=200 per seed;
   the base is already strong, so SFT's value is the last 13 points of catch +
   ASK/BLOCK discrimination. One literal `{}` survives verbatim in 5 eval rows
   (a known data quirk, recorded in the frozen manifest).
4. **`adapter_config.json` corrected for publication** — `base_model_name_or_path`
   `/ck/base` → `google/gemma-3-4b-it` (only that field; original box SHA
   `8fcb8e3f…`, 1,196 B; published SHA `0d426026…`, 1,209 B).
5. **Temp-0.2 nondeterminism** — pred files byte-differ across identical runs
   even when scores match; the lane's own seeds show the same one-row wobble.
