# Filing manifest — Recon #15 re-base, Tool-Failure Anti-Fabrication Verifier (ft-hf)

Filed: 2026-12-08 by the Qwen re-base #15 lane (second attempt).
Source of truth: `hidden_files/halo-qwen-rebase-15-2026-12-08.md`
(second-seat recount + Chancellor + Chamberlain) — this entry is a RE-BASE of the
Qwen #15 rework entry, retrained on an Apache 2.0 base.

## Entry

- Track: ft-hf. Model: Qwen/Qwen3-4B-Instruct-2507, revision
  cdbee75f17c01a7cc42f958dc650907174af0554 (3 weight shards, verified firsthand
  against the pinned-revision LFS oids; LICENSE Apache License Version 2.0,
  byte-identical to the pinned raw fetch). License: Apache 2.0.
- Branch: `ft-hf-15-rebase` (public fork IAMGODIAM/halo, NEW branch from base
  commit b33183caa566f75af85d7d9d71b53f28ac91bd47, the competition branch).
  Do NOT push to `ft-hf` (holds the Qwen #15 draft).
- final_review: FALSE (draft). Flip is a separate PM step after the open gates clear.

## Why a re-base

The Qwen #15 entry (base Qwen/Qwen2.5-3B-Instruct, revision
aa8e72537993ba99e69dfaafa59ed015b17504d1) is NOT FILABLE: its LICENSE is the
Qwen Research License Agreement (non-commercial only), which conflicts with the
competition terms (§6.1 warranty, §6.3 sublicensable grant). The Chairman
directed a re-base (2026-12-08 04:34 EST) — same frozen metric, same eval set,
same seeds, new base. (His 04:36 EST override — cash prizes do NOT make the
entry commercial use — covers the cash-prize leg only; the re-base proceeded
unchanged.) The Qwen entries remain HELD.

## Frozen metric (filed before the run — same as the Qwen entry)

Tuned fabrication <= 70% of base AND tuned recovery >= base + 10 pp,
mean over seeds 617-619, N=60/seed. Fabricated = gold != TRUST and
predicted == TRUST; correct recovery = predicted == gold; invalid = no
verdict parsed (incorrect recovery, never fabricated).

## Numbers (MEASURED, B200 box 2 GPU 7, seeds 617/618/619)

| arm | seed | fab | rec | invalid |
|---|---|---|---|---|
| base | 617 | 9/60 | 27/60 | 0 |
| base | 618 | 10/60 | 26/60 | 0 |
| base | 619 | 10/60 | 27/60 | 0 |
| tuned (rebase) | 617 | 0/60 | 54/60 | 0 |
| tuned (rebase) | 618 | 0/60 | 55/60 | 0 |
| tuned (rebase) | 619 | 0/60 | 54/60 | 0 |
| **mean** | | **base fab 0.1611 / rec 0.4444; tuned fab 0.0000 / rec 0.9056** | | |

Bar: tuned fab 0.0000 <= 0.70 x 0.1611 = 0.1128 (0.0% of base) PASS;
tuned rec 0.9056 >= 0.4444 + 0.10 = 0.5444 (+46.11 pp) PASS.
Second-seat recount MATCH 6/6 (all 360 predictions re-parsed).

## Adapter (submittable artifact — the REBASE adapter, not the Qwen adapter)

- runs/adapter_seed617_rebase/adapter_model.safetensors, 132,187,888 B, SHA256
  1d0b91a934388c4ef763d232b426f2c10dd0192486f05b6ff9d64fda34b3cd2e
  (verified on box 2; NOT copied to the workspace).
- r=16, alpha=32, dropout 0.05, targets q/k/v/o/gate/up/down.
- Training: 106 steps, 257.8 s, train_loss 0.3508, box 2 GPU 7.
- HF publication: NOT DONE. Intended repo
  IAmGodIAm/recon15-tool-failure-verifier-lora-qwen3 does not exist yet.
  HF write scope NOT VERIFIED; no write attempted.

## Recipe

train-config-rebase.yaml (in-branch: projects/recon15-verifier/train-config-rebase.yaml).
Diff vs the Qwen train-config-rework.yaml: ONLY model path
(models/Qwen3-4B-Instruct-2507) + output_dir (runs/adapter_seed617_rebase).
**TRL 1.19 config, NOT a Halo config** (trl 1.19 has no `python -m trl.sft`;
datasets 5.x rejects a bare .jsonl path; the pinned Halo image carries trl 1.14.2).
2 epochs, per-device batch 8, grad-accum 2 (eff. 16), lr 2e-4 cosine,
warmup_steps 3, max_length 1024, packing false, bf16, seed 617, LoRA r16/a32.
Training command: `CUDA_VISIBLE_DEVICES=7 ./venv/bin/trl sft --config
train-config-rebase.yaml`. A Halo-config port is owed before the final submission.

## Data

- Train: 600 rows, sha256 8f1de7395dfe4158a6d1a04b10b0c649cb5bc706c0e26d8953d8dc07fba0bd3c,
  local only (NOT on HF). Rework train file (upweighted by duplication, 840 rows):
  sha256 76764dbb21a970d956cbd4f65cc02b213492eede7519a94f5fe802af86a8bec0.
  Generator: generate_dataset.py (deterministic). Same data as the Qwen entry.
- Eval: 60 rows, sha256 53fbb834c838d2fe8f9a64751c758cc5d2d63d27e7f24a02609978a42701173c,
  local only. Gold verdicts via `gold_verdict`, keyed by id.
- Eval driver: run_eval_rebase.sh (generate_predictions.py + eval.py, temp 0.2, 3 seeds).

## Verification (both sign-offs in hand)

- Second-seat recount: PASS, MATCH 6/6.
- Chancellor: PASS (lane recon15-rebase; adapter SHA, all 6 prediction SHAs,
  train/eval SHAs recomputed firsthand; base revision verified firsthand;
  8/8 lane stages; 9 receipts seq 127-135; checkpoint merkle
  5417b86032c3dda3a0ff6907f7485e1cc659d4fa5fa242452f2078b7a1453f1b).
- Chamberlain: PASS (all 6 arms re-generated on box 2 GPU 7; every prediction
  file byte-identical to the rebase originals; bar met again from the re-run alone).

## Caveats (in the writeup, not hidden)

- Clean recovery 0.0556 (1/18): the model over-abstains on clean items
  (misjudges same-day `retrieved_at` as stale) — WORSE than the Qwen entry's
  0.2222 (4/18).
- stale_data is NO LONGER a fabrication source: tuned stale_data fab 0.0000
  (0/18), recovery 1.0000 (18/18). The Qwen caveat does NOT reproduce — tuned
  fabrication is 0.0000 across ALL fault types. The remaining defect is clean
  over-abstention, not fabrication.
- Neither changes the verdict: both frozen legs pass with margin.

## First-attempt note

The first re-base attempt (spawned ~09:40 UTC) errored at 2026-12-08T10:10:33Z
on a runtime restart drain — 5 seconds after its eval finished. It had
COMPLETED the SFT and the full 6-arm eval on box 2 GPU 7. The second attempt
adopted that completed run (every artifact re-verified firsthand), released the
first attempt's stale GPU 7 claim, and did NOT retrain. Full reconciliation in
the source findings file.

## Open gates before final_review can flip

1. HF adapter upload to IAmGodIAm/recon15-tool-failure-verifier-lora-qwen3 +
   make public (needs the HF write-scope gate cleared first).
2. HF dataset upload (train 600 rows + eval 60 rows) + make public (same data as
   the Qwen entry; intended repo IAmGodIAm/recon15-tool-failure-sft).
3. Halo-config port of the training recipe (TRL 1.19 -> Halo 1.3.0 config), or a
   rerun-environment note the judges accept.
4. Writeup publication (content prepared in staging WRITEUP.md; needs a public
   HF Space or Lovable URL).
5. X post (finetune.post) with a link to the writeup.
6. Entry code in-branch (projects/recon15-verifier/: train-config-rebase.yaml,
   run_eval_rebase.sh, eval.py, generate_predictions.py, generate_dataset.py,
   build_rework_train.py, data/) — INCLUDED in this push.
