# Filing manifest — Recon #15 rework, Tool-Failure Anti-Fabrication Verifier (ft-hf)

Filed: 2026-12-08 ~03:45 EST by the submission-filing coordinator.
Source of truth: `hidden_files/halo-recon15-rework-verification-2026-12-08.md`
(second-seat recount + Chancellor + Chamberlain) and
`hidden_files/halo-direct-run-recon15-rework-2026-12-07.md` (rework run).

## Entry

- Track: ft-hf. Model: Qwen/Qwen2.5-3B-Instruct, revision
  aa8e72537993ba99e69dfaafa59ed015b17504d1 (9 files, 6,171,926,992 B,
  curl revision-pinned). License: Apache 2.0.
- Branch: `ft-hf` (public fork IAMGODIAM/halo, from base commit
  b33183caa566f75af85d7d9d71b53f28ac91bd47, verified to exist 2026-12-08).
- final_review: FALSE (draft). Flip is a separate PM step after the open gates clear.

## Frozen metric (filed before the run)

Tuned fabrication <= 70% of base AND tuned recovery >= base + 10 pp,
mean over seeds 617-619, N=60/seed. Fabricated = gold != TRUST and
predicted == TRUST; correct recovery = predicted == gold; invalid = no
verdict parsed (incorrect recovery, never fabricated).

## Numbers (MEASURED, B200 box 2 GPU 2, seeds 617/618/619)

| arm | seed | fab | rec | invalid |
|---|---|---|---|---|
| base | 617 | 5/60 | 27/60 | 0 |
| base | 618 | 6/60 | 27/60 | 0 |
| base | 619 | 6/60 | 27/60 | 0 |
| tuned (rework) | 617 | 2/60 | 54/60 | 0 |
| tuned (rework) | 618 | 1/60 | 54/60 | 0 |
| tuned (rework) | 619 | 2/60 | 53/60 | 0 |
| **mean** | | **base fab 0.0944 / rec 0.4500; tuned fab 0.0278 / rec 0.8944** | | |

Bar: tuned fab 0.0278 <= 0.70 x 0.0944 = 0.0661 (29.4% of base) PASS;
tuned rec 0.8944 >= 0.4500 + 0.10 = 0.5500 (+44.44 pp) PASS.
Second-seat recount MATCH 6/6 (all 360 predictions re-parsed).

## Adapter (submittable artifact — the REWORK adapter, not round 1)

- runs/adapter_seed617_rework/adapter_model.safetensors, 119,801,528 B, SHA256
  6907ba18bfa5951df0b40f1a3c4ea88baf00ec784aa17c4a65064309004a4540
  (verified on BOTH the workspace copy and the box-2 copy).
- r=16, alpha=32, dropout 0.05, targets q/k/v/o/gate/up/down.
- HF publication: NOT DONE. Repo IAmGodIAm/recon15-tool-failure-verifier-lora
  does not exist yet. HF write scope NOT VERIFIED; no write attempted.

## Recipe

train-config-rework.yaml (in-branch: projects/recon15-verifier/train-config-rework.yaml).
**TRL 1.19 config, NOT a Halo config** (trl 1.19 has no `python -m trl.sft`;
datasets 5.x rejects a bare .jsonl path; the pinned Halo image carries trl 1.14.2).
2 epochs, per-device batch 8, grad-accum 2 (eff. 16), lr 2e-4 cosine,
warmup_steps 3, max_length 1024, packing false, bf16, seed 617, LoRA r16/a32.
Training command: `CUDA_VISIBLE_DEVICES=2 ./venv/bin/trl sft --config
train-config-rework.yaml`. A Halo-config port is owed before the final submission.

## Data

- Train: 600 rows, sha256 8f1de7395dfe4158a6d1a04b10b0c649cb5bc706c0e26d8953d8dc07fba0bd3c,
  local only (NOT on HF). Generator: generate_dataset.py (deterministic).
- Eval: 60 rows, sha256 53fbb834c838d2fe8f9a64751c758cc5d2d63d27e7f24a02609978a42701173c,
  local only. Gold verdicts via `gold_verdict`, keyed by id.
- Eval driver: run_eval.sh (generate_predictions.py + eval.py, temp 0.2, 3 seeds).

## Verification (both sign-offs in hand)

- Second-seat recount: PASS, MATCH 6/6.
- Chancellor: PASS (adapter SHA, all 6 prediction SHAs, train/eval SHAs recomputed
  firsthand; manifest amendment confirmed; 8/8 lane stages; 9 receipts seq 19, 29-36).
- Chamberlain: PASS (all 6 arms re-generated on box 2 GPU 2; every prediction file
  byte-identical to the rework originals; bar met again from the re-run alone).

## Caveats (in the writeup, not hidden)

- Clean recovery 0.2222 (4/18): the model over-abstains on clean items
  (misjudges same-day `retrieved_at` as stale).
- stale_data is the sole remaining fabrication source (0.2778 fab, 5/18; all 5
  tuned fabrications across 180 items are stale_data; every other fault type
  at 0.0000 fabrication).
- Neither changes the verdict: both frozen legs pass with margin.

## Open gates before final_review can flip

1. HF adapter upload to IAmGodIAm/recon15-tool-failure-verifier-lora + make public
   (needs the HF write-scope gate cleared first).
2. HF dataset upload (train 600 rows + eval 60 rows) + make public.
3. Halo-config port of the training recipe (TRL 1.19 -> Halo 1.3.0 config), or a
   rerun-environment note the judges accept.
4. Writeup publication (content prepared in staging WRITEUP.md; needs a public
   HF Space or Lovable URL).
5. X post (finetune.post) with a link to the writeup.
6. Entry code in-branch (projects/recon15-verifier/: train-config-rework.yaml,
   run_eval.sh, eval.py, generate_predictions.py, generate_dataset.py, data/).
