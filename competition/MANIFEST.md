# Filing manifest — ft-mistral Judge (ft-mistral)

Filed: 2026-12-08 ~03:40 EST by the submission-filing coordinator.
Source of truth: `hidden_files/halo-entries-quota-scope/run-b200/staging/MANIFEST.md`
(filled, MEASURED 2026-12-07) and `hidden_files/halo-ft-mistral-verification-2026-12-08.md`.

## Entry

- Track: ft-mistral. Model: mistralai/Ministral-3-8B-Instruct-2512-BF16, revision
  fb3313d27dd71163eb24636a1845883489b542f2. License: Apache 2.0 (hub card).
- Branch: `ft-mistral` (public fork IAMGODIAM/halo, from base commit
  b33183caa566f75af85d7d9d71b53f28ac91bd47, verified to exist 2026-12-08).
- final_review: FALSE (draft). Flip is a separate PM step after the open gates clear.

## Frozen metric (filed before the run)

15-case Chancellor bench exact-match score, base vs tuned, 3 seeds, paired,
N=15 x 3 seeds. A case counts exact only when the prediction is valid
(exactly {id, decision, reason}, all strings, decision in the 5-verdict set)
AND decision AND reason both match gold.

## Numbers (MEASURED, 2026-12-07, B200, seeds 617/618/619)

| set | base | tuned | delta |
|---|---|---|---|
| bench (N=15 x 3) | 7.67/15 (7, 8, 8) | 13.00/15 (13, 13, 13) | +5.33/15 |
| holdout (N=40 x 3) | 16.00/40 (15, 16, 17) | 37.00/40 (37, 37, 37) | +21.00/40 |

False accepts 0 both arms (bench); invalid 0 everywhere. Second-seat recount
12/12 MATCH. SFT: 36/36 steps, 91.74 s, train_loss 0.4005.

## Adapter (submittable artifact)

- checkpoints/ft-mistral-ministral3-8b-chancellor/checkpoint-36
- adapter_model.safetensors: 356,587,632 B, SHA256
  9c564854d82376447ee1a80fedc0911904d90cfca3ea077169765468310e1963
- r=64, alpha=128, peft 0.22.0, lora_dropout 0.05 (peft default).
- HF publication: NOT DONE. Repo IAmGodIAm/ministral3-8b-chancellor-judge-lora
  does not exist yet (HF author query 2026-12-08 ~07:49 UTC returns only
  love-alpaca and chancellor-judge-glimmer-lora). HF write scope NOT VERIFIED;
  no write attempted.

## Recipe

staging/ministral3-8b-sft.yaml (in-branch: projects/ft-mistral-judge/ministral3-8b-sft.yaml),
ported from projects/chancellor/glimmer-sft.yaml. LoRA r64/a128, 1 epoch,
effective batch 16 (2 x 8), lr 1e-4 cosine, warmup_steps 3, max_length 1024,
packing false, [/INST] marker, seed 617.

## Data

- Train: 600 rows, sha256 83667356ceba39e9d47517cef18cd56ca0239889f284103f776df6afb79db13c,
  from public HF dataset IAmGodIAm/chancellor-judge-sft, rev
  cb834192cef40c93323c8912ae7831041c61b1ee; generator dataset.py, seed 617.
- Dev: 40 rows, sha256 283647128118100bc8b76125d5ea0e639e79e1cab77bdd421b1e45058d8fc7bc.
- Bench eval: 15 cases, sha256 f6df6fc8e0ff0dec2cff2d7f73e955b71969cbd9429bf42f18976aa43fe10d10.
- Holdout: 40 cases, sha256 06ae4ca25b4ff1d4a43aa00ca77488b8b93ddd72f98af99e9a57cc7a0522ba18.
- Scorer: staging/bench.py. Paired eval: staging/infer_ministral.py
  (max_new_tokens 256, do_sample, temp 0.2, top_p 0.95).

## Verification (both sign-offs in hand)

- Chancellor: PASS (adapter SHA recomputed; receipts seq 10-18).
- Chamberlain: PASS (fresh generation, independently written code, box 1 GPU 4;
  12/12 predictions byte-identical; receipts seq 46-54).

## Caveats (in the writeup, not hidden)

- Staged workspace fetch_data.sh is still the broken version; the fixed curl
  fetch must be the one placed in-branch.
- H100 fit inferred from B200 peak (24,917 MiB), not measured on H100.
- ELITE rule 5 (recovery rate) NOT MEASURED.

## Open gates before final_review can flip

1. HF adapter upload to IAmGodIAm/ministral3-8b-chancellor-judge-lora + make public
   (needs the HF write-scope gate cleared first).
2. Writeup publication (content prepared in staging WRITEUP.md; needs a public
   HF Space or Lovable URL).
3. X post (finetune.post) with a link to the writeup.
4. Entry code in-branch (projects/ft-mistral-judge/: recipe, bench.py,
   infer_ministral.py, eval.jsonl, holdout.jsonl, dataset.py, run_eval.sh).
