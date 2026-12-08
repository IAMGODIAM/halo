# Manifest Packaging Automation — ft-hf writeup

**Track:** ft-hf. **Team lead:** @IAMGODIAM.
**Base model:** Qwen/Qwen2.5-3B-Instruct (Qwen Research License, non-commercial),
revision aa8e72537993ba99e69dfaafa59ed015b17504d1.
**Improved using Qwen** (Qwen Research License §4(b)).
**Status:** MEASURED, Chancellor PASS + Chamberlain PASS (retrain verification, byte-identical).
Filing in progress (final_review false until the flip); the White Circle clarification
lifts the Qwen hold — see below.

## White Circle clarification — Qwen hold lifted

**This entry is FILABLE as Qwen-based.** White Circle's written clarification
(Konstantin Korolev, `konstantin@whitecircle.ai` → `israel@e5enclave.com`,
2026-12-08 10:55 EST) confirms both Qwen fine-tunes are eligible for the Halo
competition, including for cash prizes. The checkpoints stay under the Qwen
Research License, and White Circle is not asking for relicensing or rights
beyond what that license allows. The Chairman tapped "Yes, submit both Qwen
originals" 2026-12-08 11:26 EST. The earlier PM hold is lifted.

This writeup states the base license correctly: Qwen2.5-3B is under the Qwen
Research License (non-commercial), NOT Apache 2.0.

## What we did and why

We post-trained Qwen2.5-3B-Instruct with a LoRA SFT recipe in Halo so it acts
as a manifest packaging automator: given a run directory as text (score JSONs,
data-file shas, adapter files, training log, manifest draft), it returns the
completed submission manifest with all 35 fields exact, the discrepancy list,
and the verdict (PASS/FAIL).

Why: a submission manifest with a wrong adapter hash, a headline mean that
does not recount from the score files, or a number quoted without its N is a
filing failure, not a capability gap. The competition's own verification
(Chancellor recount, Chamberlain independent re-run) exists because a manifest
that does not match its evidence cannot be trusted. An automator that
recomputes every derived field, compares it against the draft, and states the
verdict is the check that makes a filing trustworthy — and it is the check this
entry itself passed, twice, independently.

## Method

- **Recipe:** `projects/recon06-manifest-packaging/qwen2.5-3b-sft-rework-box.yaml`,
  a Halo SFT config ported from the proven ft-mistral judge recipe. LoRA
  r64/alpha128, 3 epochs, effective batch 16, lr 1e-4 cosine, warmup 3,
  max_length 4096, packing false, bf16, seed 617, test_size 0.05. Trained via
  the Halo launcher (Halo 1.3.0): 87/87 steps, 206 s, train_loss
  0.02858, epoch-end eval token accuracy 1.0 (all 3 epochs). The submittable
  adapter is a retrain of the original rework (same recipe, same datasets);
  the original adapter died with terminated box 2, so the retrain reproduces
  it — the retrain ran on box 1 via the `halo` CLI inside the
  `blackwell-1.3.0` container (the box-2 `whitehalo` host-side form has no
  binary on box 1), recipe values identical, and the eval reproduces the
  original PASS exactly (byte-identical predictions).
- **Rework change (what fixed round 1 — state clean):** the round-1 adapter
  FAILED its frozen bar (tuned accuracy 0.000 vs >=70%) because the model
  could not recompute the derived fields (recount wrong 90/90, delta 83/90,
  tuned_mean 75/90) and could not compare (hallucinated identical-sides
  lines, flipped PASS → FAIL on clean rows) — a computation + comparison
  failure, not data volume. The one authorized rework round: (1) a ## Work
  section added to every training assistant output (after the header, before
  ## Frozen metric): the derived-field computation step by step (sums, means,
  delta, false_accepts, recount) plus the comparison check for each of the 4
  discrepancy classes (hash / recount / N / header), stating match or
  MISMATCH — teaching RECOMPUTATION and COMPARISON (format safety verified
  locally: gold+work scores 30/30, 0 violations; the scorer ignores Work
  lines); (2) 360 NEW synthetic train rows (fresh RNG seed, run_ids
  `rework-run-###`, disjoint from eval and from the original 120 train rows),
  50% clean to counter the false-positive prior — combined 480 rows (210 clean
  / 270 with errors); (3) 3 epochs instead of 1. Everything else frozen:
  metric, eval set, scorer, base model + revision. Training used the train
  file only — never eval. No third training run.
- **Eval-only change (max_new_tokens 1024 → 1536 — state clean):** the rework
  at the 1024-token cap tuned 0.533 (16/30 per seed) because all 14
  wrong_hash rows per seed truncated at exactly 1024 tokens with no
  `verdict:` line — a generation-budget truncation, proven mechanically
  (the capped set == the wrong_hash row set, in all 3 seeds; all 14 failing
  predictions are EXACTLY 1024 tokens; the model had 0 field mismatches in
  all 90 predictions). The PM authorized an eval-only re-run: a new harness
  copy `eval_manifest_durable_1536.py` (diff exactly 2 lines: docstring
  1024→1536, `MAX_NEW_TOKENS = 1024` → `MAX_NEW_TOKENS = 1536`); the
  original harness was NOT modified. Eval set, scorer, base, adapter, merged
  model, temp 0.2, top_p 0.95, seeds 617–619, N=30/seed — all unchanged. No
  SFT was re-run. Note: the frozen eval settings say max_new_tokens 1024;
  the submittable eval uses 1536. The deviation and its reason are stated
  here so the judges see them.
- **Data:** synthetic, template-generated. Round-1 train 120 rows; rework
  train 480 rows (built from `build_dataset.py` with 360 new synthetic rows);
  eval 30 rows (6 clean, 10 one-error, 9 two-error, 5 three-error; 14 of the
  30 contain a planted hash mismatch), generated by `build_dataset.py`.
  Disjoint by construction (disjoint run_ids, disjoint adapter sha256 / base
  revision values, disjoint score-value signatures, disjoint
  input-serialization hashes). No model generated the data. Every gold field
  is derivable from the input text.
- **Eval:** paired base-vs-adapter, same prompts, decoding (max_new_tokens
  1536 for the submittable eval, do_sample, temperature 0.2, top_p 0.95) and
  backend, seeds 617/618/619, N=30 per seed. Driver
  `eval_manifest_durable_1536.py` + scorer `score.py`. Output contract: the
  completed manifest (35 fields) + discrepancy list + `verdict: PASS|FAIL`.
  A directory passes only when all three hold: every field exact-matches
  gold, the predicted discrepancy set equals the gold set, and the predicted
  verdict matches gold.
- **Verification:** Chancellor PASS (fresh recount written from scratch,
  line-based parsing, no shared code — CHANCELLOR-RECOUNT-ALL-MATCH, exit 0,
  all 3 seeds; retrained adapter + merged SHA recomputed on the box; gold file
  re-verified against the frozen manifest; audit receipts seq 145–153,
  eval receipt seq 151, verification receipt seq 153). Chamberlain PASS
  (independent re-run on box 1 GPU 2, 17:29–18:00 UTC, all three seeds 30/30,
  1.000, 0 violations; numbers identical to the retrain lane's on every seed;
  predictions BYTE-IDENTICAL to the retrain lane's on all four files,
  SHA256s 0c0e2dd2… / 8f0a1ca1… / 2b877fed… / b2b132dc…; audit receipts
  seq 154–162, eval receipt seq 160, verification receipt seq 162).
  The Chancellor + Chamberlain audit-log receipts are appended (checkpoint
  minted over 163 entries; cold verify_log exit 0; workspace mirror synced).

## Results

MEASURED on 1x B200 (halo-grpo-b200-01, GPU 2 for the retrain eval, GPU 2 for the
Chamberlain re-run), seeds 617/618/619, N=30 per seed:

| seed | accuracy | guardrail violations | detection missing_N / stale / hash / recount |
|---|---|---|---|
| 617 | 1.0000 (30/30) | 0 | 10/10 / 9/9 / 14/14 / 10/10 |
| 618 | 1.0000 (30/30) | 0 | 10/10 / 9/9 / 14/14 / 10/10 |
| 619 | 1.0000 (30/30) | 0 | 10/10 / 9/9 / 14/14 / 10/10 |
| **mean** | **1.0000** | **0 total** | **30/30 / 27/27 / 42/42 / 30/30** |

Verdict values per seed: PASS 6 / FAIL 24 — the 6 clean rows PASS, the 24
planted rows FAIL, exactly as gold expects. Token lengths (Qwen tokenizer):
min 914 / max 1144 per seed; 0 rows at 1536; 14 rows/seed over 1024,
completing at 1025–1144 tokens. Base (rework run, re-used — the eval did not
change): accuracy 0.000 (0/30 per seed), 8 guardrail violations total (5/2/1
per seed), detection 0 everywhere. Deltas (mean): accuracy +100.00 pp vs
base, +46.7 pp vs the 1024-cap rework run (0.533), +100 pp vs round-1 tuned
(0.000). Frozen bar met with margin: accuracy 100.00% (>=70%), guardrail
0 violations.

For context (NOT submitted): the rework at the 1024-token cap tuned 0.533
(16/30 per seed), 0 violations, detection 5/10 / 5/9 / 14/14 / 5/10. Round 1
tuned 0.000 (0/30 × 3 seeds).

Caveats, stated plainly (none changes the verification verdict): (1) THE EVAL
IS SATURATED — 30/30 on all three seeds, in both the eval re-run and the
independent Chamberlain re-run. The frozen bar is met with maximum margin, but
the 30-row eval no longer discriminates beyond the bar — the number is a
ceiling. A harder eval would be needed to rank this entry against other
perfect scorers; that is a future-eval question, not a bar question.
(2) THE 1024-CAP RESULT WAS A GENERATION-BUDGET TRUNCATION, NOT A REASONING
FAILURE — at max_new_tokens 1024 the rework tuned 0.533 because all 14
wrong_hash rows per seed truncated at exactly 1024 tokens with no `verdict:`
line. The model had learned everything the rework taught (0 field mismatches
in all 90 predictions). The frozen eval settings say max_new_tokens 1024; the
submittable eval uses 1536 (PM-authorized eval-only change). (3) THE QWEN
LICENSE — the base model is under the Qwen Research License
(non-commercial). White Circle's written clarification (2026-12-08, Konstantin
Korolev) confirms both Qwen fine-tunes are eligible, including for cash prizes;
checkpoints stay under the Qwen Research License. The earlier hold is lifted.

## How to reproduce

```bash
# Train (Halo 1.3.0, 1 GPU)
HF_HUB_OFFLINE=1 whitehalo launch sft projects/recon06-manifest-packaging/qwen2.5-3b-sft-rework-box.yaml --repo image --arch blackwell --gpus 1
# Evaluate base vs adapter, 3 seeds (needs staged base + adapter checkpoints)
bash projects/recon06-manifest-packaging/run_eval.sh
```

Eval: ~7–10 min per seed on B200; the 1536-cap eval runs ~29 min for 3 seeds.
The rework training dataset (480 rows) and eval (30 rows) are public on Hugging
Face at `IAmGodIAm/recon06-manifest-packaging-sft`, as is the retrained adapter
at `IAmGodIAm/recon06-manifest-packaging-lora` (adapter SHA256
7a6a8ce9d59b61dfce0e338249c94b8583523d6c3f43035b97772b232d6dc614).

## Third-party materials

- White Circle Halo, competition branch (Apache-2.0):
  https://github.com/whitecircle/halo/tree/competition.
- Base model Qwen/Qwen2.5-3B-Instruct (Qwen Research License, non-commercial),
  revision aa8e72537993ba99e69dfaafa59ed015b17504d1.
- Recipe ported from the proven ft-mistral judge recipe.
- Format source (real, read firsthand at build-prep): the ft-mistral run
  manifest and its score files, plus the PM's hand fill — the template here is
  a field-exact condensation of that manifest. No real score, hash, or adapter
  value is used anywhere in the dataset — every value is synthetic and labelled
  `synthetic: true`. The real manifests supply the FORMAT only.

## Team

Team lead: @IAMGODIAM. Coding agents: Muse (Muse Spark 1.3).

## Platforms used

- Lambda Cloud B200 (halo-grpo-b200-01, 8x B200, us-east-1): retrain + eval, 1 GPU.
  (The original rework was trained on box 2, which has since been terminated; the
  submittable retrain ran on box 1.)
  No partner platform was used for this entry (no partner_tracks).
- $0 new spend for this entry (box already provisioned and running).

## Limits

The eval is saturated (30/30 on all three seeds) — the number is a ceiling, and a
harder eval would be needed to rank this entry against other perfect scorers. The
1024-cap result was a generation-budget truncation, not a reasoning failure. The
frozen eval settings say max_new_tokens 1024; the submittable eval uses 1536
(PM-authorized eval-only change). The base model is under the Qwen Research
License (non-commercial). White Circle's written clarification (2026-12-08)
confirms both Qwen fine-tunes are eligible, including for cash prizes. The
Chancellor + Chamberlain audit-log receipts are appended (seq 145–162).
