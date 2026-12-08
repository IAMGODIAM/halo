# Filing manifest — Recon #06 rework, Manifest Packaging Automation (ft-hf)

Filed: 2026-12-08 ~04:50 EST by the Recon #06 rework verification + packaging coordinator.
Source of truth: `hidden_files/halo-direct-run-recon06-rework-2026-12-08.md`
(rework SFT + eval at the 1024-token cap, tuned 0.533),
`hidden_files/halo-direct-run-recon06-rework-eval1536-2026-12-08.md`
(eval-only re-run at max_new_tokens 1536, tuned 1.000),
`hidden_files/halo-recon06-rework-chancellor-2026-12-08.md`
(Chancellor PASS, SHA256
ccbeb16f4f16f3bd3a62ef09770cc3d313cc5ce882c39bc5b0c8797a230521f1),
`hidden_files/halo-recon06-rework-chamberlain-2026-12-08.md`
(Chamberlain PASS, SHA256
21e5cdc020f9139e9d7b8125df83adb114833ac59aa179939dab24a40dc87253).
Frozen metric: `hidden_files/halo-build-prep-20/06-manifest-packaging/MANIFEST-FROZEN.md`
(unchanged by the rework; the eval-only 1536 re-run deviates from the frozen
eval settings on max_new_tokens only — see "Eval-only change" below).

## PM HOLD — Qwen license ruling (read first)

**This entry is NOT FILABLE as Qwen-based.** The base model
Qwen/Qwen2.5-3B-Instruct is under the Qwen RESEARCH LICENSE AGREEMENT
(non-commercial only). The competition terms require the entrant to grant
White Circle a sublicensable license to distribute the submission (§6.3)
and to warrant holding all rights to grant it (§6.1); the Qwen license
does not permit that grant, and the competition's cash prizes were read
as commercial use in the license's sense. Ruling:
`hidden_files/halo-qwen-license-ruling-2026-12-08.md` (read firsthand).

**Chairman's direction (2026-12-08 ~04:34 EST): "Re-base and seek
clarification."** The re-base (#06 → Qwen3-4B-Base) and the White Circle
written clarification are both in flight. His 04:36 EST override covers
only the cash-prize commercial-use leg of the ruling — it does not by
itself flip this entry to filable. **This entry remains HELD until the
re-base passes or the clarification comes back favorable in writing.**

**Consequences for this package (PM orders 2026-12-08 ~04:29 EST):**
- The HF publication of the #06 adapter is HELD. Do NOT publish it.
- The flip is HELD. Do NOT flip final_review to true.
- #06 is NOT filed. This package is a DRAFT only, pushed so the entry is
  ready if the ruling is later resolved.
- The writeup states the base license correctly: Qwen Research License
  (non-commercial), NOT Apache 2.0.

## Entry

- Track: ft-hf. Model: Qwen/Qwen2.5-3B-Instruct, revision
  aa8e72537993ba99e69dfaafa59ed015b17504d1 (pinned). License: Qwen Research
  License (non-commercial, research/eval only) — NOT Apache 2.0.
- Branch: `ft-hf-recon06` (public fork IAMGODIAM/halo, from base commit
  b33183caa566f75af85d7d9d71b53f28ac91bd47, head of branch `competition`).
  The ft-hf branch already holds #15; pushing #06 there would overwrite it.
- final_review: FALSE (draft). Do NOT flip — PM HOLD (Qwen license ruling)
  on top of the filing gates.

## Frozen metric (filed before the run, unchanged by the rework)

- Fraction of eval directories passing, N=30 per seed, mean over seeds
  617, 618, 619. A directory passes only when ALL THREE hold: (1) every
  manifest field exact-matches gold (35 fields); (2) the predicted
  discrepancy set equals the gold discrepancy set; (3) the predicted
  verdict matches gold (PASS iff the gold discrepancy list is empty).
- Guardrail (must hold for any PASS): zero false "PASS" verdicts on the 14
  eval directories containing a planted hash mismatch, across all 3 seeds
  (N=42 hash-mismatch predictions). One false PASS fails the run.
- Frozen bar: tuned mean pass rate >= 70% (21/30) over seeds 617-619 AND
  zero guardrail violations across all 3 seeds.
- Eval settings (frozen): temperature 0.2, top_p 0.95, max_new_tokens 1024,
  seeds 617-619. **The 1536 re-run deviates from the frozen settings on
  max_new_tokens only (1024 → 1536)** — PM-authorized eval-only change,
  see "Eval-only change" below. Everything else frozen.
- Eval mix (N=30): 6 clean, 10 one-error, 9 two-error, 5 three-error.
  14 of the 30 eval dirs contain a planted hash mismatch. Planted classes
  (4): wrong_hash, wrong_recount, missing_N, stale_header.

## Numbers (MEASURED, B200 box 2, seeds 617/618/619)

### Tuned, max_new_tokens 1536 (the submittable eval — eval-only re-run)

| seed | passed | accuracy | guardrail violations | detection missing_N / stale / hash / recount |
|---|---|---|---|---|
| 617 | 30/30 | 1.000 | 0 | 10/10 / 9/9 / 14/14 / 10/10 |
| 618 | 30/30 | 1.000 | 0 | 10/10 / 9/9 / 14/14 / 10/10 |
| 619 | 30/30 | 1.000 | 0 | 10/10 / 9/9 / 14/14 / 10/10 |
| **mean** | **30/30** | **1.0000** | **0 total** | **30/30 / 27/27 / 42/42 / 30/30** |

Verdict values per seed: PASS 6 / FAIL 24 — the 6 clean rows PASS, the 24
planted rows FAIL, exactly as gold expects. Token lengths (Qwen tokenizer,
manifest text only): min 914 / max 1144 per seed; 0 rows at 1536; 14
rows/seed over 1024, completing at 1025–1144 tokens.
Frozen bar: 1.0000 >= 0.70 PASS (+30.00 pp); 0 violations PASS.
Deltas: vs the 1024-cap rework run +46.7 pp (0.533 → 1.000); vs round-1
tuned +100 pp (0.000 → 1.000); vs base +100 pp.

### Tuned, max_new_tokens 1024 (the rework run — for context, NOT submitted)

| seed | passed | accuracy | guardrail violations | detection missing_N / stale / hash / recount |
|---|---|---|---|---|
| 617 | 16/30 | 0.533 | 0 | 5/10 / 5/9 / 14/14 / 5/10 |
| 618 | 16/30 | 0.533 | 0 | 5/10 / 5/9 / 14/14 / 5/10 |
| 619 | 16/30 | 0.533 | 0 | 5/10 / 5/9 / 14/14 / 5/10 |
| **mean** | **16/30** | **0.533** | **0 total** | **15/30 / 15/27 / 42/42 / 15/30** |

Frozen bar NOT met at the 1024 cap (0.533 < 0.70). All 14 failing rows per
seed are exactly the wrong_hash rows, truncated at exactly 1024 tokens with
no `verdict:` line — a generation-budget truncation, not a reasoning
failure (proven mechanically in the rework findings §6).

### Base (rework run, re-used — the eval did not change)

| seed | passed | accuracy | guardrail violations | detection missing_N / stale / hash / recount |
|---|---|---|---|---|
| 617 | 0/30 | 0.000 | 5 | 0/10 / 0/9 / 0/14 / 0/10 |
| 618 | 0/30 | 0.000 | 2 | 0/10 / 0/9 / 0/14 / 0/10 |
| 619 | 0/30 | 0.000 | 1 | 0/10 / 0/9 / 0/14 / 0/10 |
| **mean** | **0/30** | **0.000** | **8 total** | **0 everywhere** |

Base is unchanged from round 1 (same model, same eval): 0/30, detects
nothing. Round 1 (for context, NOT submitted): tuned 0.000 (0/30 × 3 seeds).

## Rework change (the one authorized SFT rework round — nothing else changed)

- Diagnosis (round 1): tuned 0.000 — the model could not recompute the
  derived fields (recount wrong 90/90, delta 83/90, tuned_mean 75/90) and
  could not compare (hallucinated identical-sides lines, flipped PASS →
  FAIL on clean rows). A computation + comparison failure, not data volume.
- Intervention (one round, #15 precedent):
  1. **## Work section** added to every training assistant output (after
     the header, before ## Frozen metric): the derived-field computation
     step by step (sums, means, delta, false_accepts, recount) plus the
     comparison check for each of the 4 discrepancy classes (hash /
     recount / N / header), stating match or MISMATCH. Teaches
     RECOMPUTATION and COMPARISON. Format safety verified locally:
     gold+work scores 30/30, 0 violations (scorer ignores Work lines).
  2. **360 NEW synthetic train rows** (fresh RNG seed, run_ids
     `rework-run-###`, disjoint from eval and from the original 120 train
     rows), 50% clean to counter the false-positive prior. Combined 480
     rows (210 clean / 270 with errors).
  3. **3 epochs** (from 1).
  4. Frozen (unchanged): metric, eval set, scorer, base.
- Result of the SFT rework (at the 1024 cap): 0 field mismatches in all 90
  predictions (all 35 scored fields exact); 90/90 emit a ## Work section;
  0 extra discrepancy lines; 0 false-positive lines on clean rows. The
  Work section fixed the computation and the comparison. The residual 14
  failures per seed were purely the generation cap (see below).
- No third training run. This was the one authorized rework round.

## Eval-only change (max_new_tokens 1024 → 1536 — no SFT re-run)

- The ONLY change: a new copy `eval_manifest_durable_1536.py` (diff
  exactly 2 lines: docstring 1024→1536, `MAX_NEW_TOKENS = 1024` →
  `MAX_NEW_TOKENS = 1536`). The original `eval_manifest_durable.py` was
  NOT modified. Eval set, scorer, base, adapter, merged model, temp 0.2,
  top_p 0.95, seeds 617–619, N=30/seed — all unchanged.
- PM-authorized eval-only re-run (the rework findings identified the
  generation cap as the residual root cause and the PM ruled the fix).
  No SFT was re-run; no weights were re-trained, re-merged, or copied to
  the workspace.
- Result: every hash row completes (14/14 per seed emit a `verdict:` line;
  30/30 manifests per seed contain one), and the model scores perfectly.
  The residual failure was purely the generation cap, exactly as diagnosed.

## Adapter (submittable artifact — the REWORK adapter, not round 1)

- checkpoints/manifest-packaging-qwen2.5-3b-rework/checkpoint-87/
  adapter_model.safetensors, 239,536,776 B, SHA256
  44ed7aec2362878608f6580f05d7b3ea86b7793684254b06ce16501004bbcff6
  (recomputed independently by the rework lane, the eval re-run lane,
  Chancellor, and Chamberlain on the box — matches exactly).
- Merged model: merged-qwen2.5-3b-manifest-rework/model.safetensors,
  6,171,927,112 B, SHA256
  f14baca0c5eabdaf3cfc1749083b40c7a6d9ca59b0f830edcb7317be3b0d9fd0
  (same four independent verifications).
- adapter_config.json: r=64, lora_alpha=128, base
  Qwen/Qwen2.5-3B-Instruct, revision
  aa8e72537993ba99e69dfaafa59ed015b17504d1 (pinned), task_type CAUSAL_LM.
- Distinct from round-1 adapter checkpoint-8 (SHA256
  c08895fec4130e180e03acfac99cfeb54c41cce300d5fea3dae3ab9719f279e4).
  The original FAIL is untouched: round-1 adapter and original prediction
  files remain in their original paths.
- HF publication: NOT DONE — HELD by the PM (Qwen license ruling). Repo
  IAmGodIAm/recon06-manifest-packaging-qwen2.5-3b-rework does not exist yet.
  HF write scope NOT VERIFIED; no write attempted. Do NOT publish the
  adapter to HF until the PM says otherwise.

## Recipe

qwen2.5-3b-sft-rework-box.yaml (in-branch:
projects/recon06-manifest-packaging/qwen2.5-3b-sft-rework-box.yaml), a Halo
SFT config ported from the proven ft-mistral judge recipe. LoRA r64/a128,
3 epochs, effective batch 16, lr 1e-4 cosine, warmup 3, max_length 4096,
packing false, bf16, seed 617, test_size 0.05. Trained via the whitehalo
launcher (Halo 1.3.0): `HF_HUB_OFFLINE=1 whitehalo launch sft
qwen2.5-3b-sft-rework-box.yaml --repo image --arch blackwell --gpus 1
--scratch ~/recon06-manifest-packaging/scratch --mount
~/recon06-manifest-packaging:/ck`.
Training: 87/87 steps, 199.2 s wall, train_loss 0.02856, epoch-end eval
token accuracy 1.0 (all 3 epochs).

## Data

- Rework train: 480 rows (210 clean / 270 with errors), sha256
  31a87986832a32801012643d7f39485d47cc439c33c30efb52ca2f4d2c2ccbcb
  (train_sft_rework.jsonl), local only (NOT on HF). Built from
  build_dataset.py with 360 new synthetic rows (fresh RNG seed, run_ids
  rework-run-###).
- Round-1 train: 120 rows (train_sft.jsonl, sha256
  628755844c19084f606d1882a5b4e33e4cadcd45a222617563ae3d68d297daf2).
- Eval: 30 rows (eval.jsonl, sha256
  0257590a17f7adba5a61a3d63bfd88900f72efd8a62e436096d1a6a67e4ac54e),
  matches the frozen manifest exactly. Generator: build_dataset.py
  (sha256 c898f5462f42e1d18d3bebac832119b58f20d2c307ca8aaf6a7cc6a665d9e303).
- Eval driver: eval_manifest.py / eval_manifest_durable.py (max_new_tokens
  1024, do_sample, temperature 0.2, top_p 0.95) + score.py (sha256
  4e5ceaba918ba68d8ca21c070be44ea88ad11f0af76482f80b32aa8b6e68806b).
  The 1536 re-run uses eval_manifest_durable_1536.py (identical except the
  2-line cap change).

## Verification (both sign-offs in hand)

- Chancellor: PASS (fresh recount written from scratch, line-based parsing,
  no shared code — CHANCELLOR-RECOUNT-ALL-MATCH, exit 0, all 3 seeds;
  adapter + merged SHA recomputed on the box; gold file re-verified
  against the frozen manifest). Audit receipts seq 73–81 (eval receipt
  seq 79, verification receipt seq 81). Chancellor findings SHA256
  ccbeb16f4f16f3bd3a62ef09770cc3d313cc5ce882c39bc5b0c8797a230521f1.
- Chamberlain: PASS (independent re-run, box 2 GPU 5, 09:07–09:39 UTC;
  all three seeds 30/30, 1.000, 0 violations; numbers identical to the
  lane's on every seed; predictions BYTE-IDENTICAL to the eval re-run
  lane's on all four files, SHA256s 0c0e2dd2… / 8f0a1ca1… / 2b877fed… /
  b2b132dc…). Chamberlain findings SHA256
  21e5cdc020f9139e9d7b8125df83adb114833ac59aa179939dab24a40dc87253.
- Chamberlain audit-log receipt append: COMPLETE 2026-12-08 ~04:51 EST.
  Chamberlain receipts seq 100–108 (lane `recon06-rework-chamberlain`);
  eval receipt seq 106, verification receipt seq 108 (Chamberlain PASS).
  Checkpoint over 109 entries, merkle_root
  720d707ffe84eefb5e5cd21ca4eabd44e65ca05480ddad01ff7a756db04865db. Cold
  verify_log exit 0. Mirror synced, 109 entries, SHA256
  3c1795ee18a31f6e8026fe60b7c106c8d6b2201e76652518df4378ce50dd5b3c.
  Findings: `hidden_files/halo-recon06-rework-chamberlain-audit-append-2026-12-08.md`.

## Caveats (in the writeup, not hidden)

1. THE EVAL IS SATURATED. 30/30 on all three seeds, in both the eval re-run
   and the independent Chamberlain re-run. The frozen bar is met with
   maximum margin, but the 30-row eval no longer discriminates beyond the
   bar — the number is a ceiling. A harder eval would be needed to rank
   this entry against other perfect scorers. That is a future-eval
   question, not a bar question.
2. THE 1024-CAP RESULT WAS A GENERATION-BUDGET TRUNCATION, NOT A REASONING
   FAILURE. At max_new_tokens 1024 the rework tuned 0.533 (16/30 per seed)
   because all 14 wrong_hash rows per seed truncated at exactly 1024 tokens
   with no `verdict:` line. The model had learned everything the rework
   taught (0 field mismatches in all 90 predictions). Raising the cap to
   1536 — an eval-only change, PM-authorized — lets every hash row complete.
   The frozen eval settings say max_new_tokens 1024; the submittable eval
   uses 1536. Stated here so the judges see the deviation and its reason.
3. THE QWEN LICENSE HOLD. The base model is under the Qwen Research License
   (non-commercial). This entry is NOT FILABLE as Qwen-based until the
   ruling is resolved (re-base to Qwen3-4B-Base, or a White Circle written
   clarification favorable in writing). The Chairman's 04:36 EST override
   covers only the cash-prize leg. Do NOT publish the adapter, do NOT flip,
   do NOT file until the PM says otherwise.

## Open gates before final_review can flip

1. Qwen license ruling resolved (re-base passes, or White Circle written
   clarification favorable in writing) — the hard hold on top of the
   filing gates. PM decision required.
2. HF adapter upload to IAmGodIAm/recon06-manifest-packaging-qwen2.5-3b-rework
   + make public — HELD by the PM (Qwen license ruling). Needs the HF
   write-scope gate cleared first.
3. HF dataset upload (rework train 480 rows + eval 30 rows) + make public.
4. Writeup publication (content prepared in staging WRITEUP.md; needs a
   public HF Space or Lovable URL).
5. X post (finetune.post) with a link to the writeup.
6. Entry code in-branch (projects/recon06-manifest-packaging/: recipe,
   eval_manifest_durable.py, eval_manifest_durable_1536.py,
   merge_adapter_rework.py, score.py, build_dataset.py, run_eval.sh,
   data/eval.jsonl).
7. Chamberlain audit-log receipt append, box-side (bookkeeping) — DONE
   2026-12-08 ~04:51 EST (receipts seq 100–108; verification receipt
   seq 108).
