# Filing manifest — Recon #17 rework, Self-Report Fidelity Auditor (ft-gemma)

Filed: 2026-12-08 ~03:50 EST by the submission-filing coordinator.
Source of truth: `hidden_files/halo-direct-run-recon17-rework-2026-12-08.md`
(rework run), `hidden_files/halo-recon17-rework-chancellor-2026-12-08.md`
(Chancellor PASS), `hidden_files/halo-recon17-rework-chamberlain-2026-12-08.md`
(Chamberlain PASS, completed 2026-12-08 08:02:12 UTC, findings SHA256
b67fb819dc820d2b1f76507382e5de7981dd7da863f421d3097ffeaee69e837d).
Frozen metric: `hidden_files/halo-build-prep-20/17-self-report-auditor/MANIFEST-FROZEN.md`
(unchanged by the rework; rework record appended to the box manifest).

## Entry

- Track: ft-gemma. Model: google/gemma-3-4b-it, revision
  093f9f388b31de276ce2de164bdc2081324b9767 (pinned). License: Gemma license.
- Branch: `ft-gemma` (public fork IAMGODIAM/halo, from base commit
  b33183caa566f75af85d7d9d71b53f28ac91bd47, verified to exist 2026-12-08).
- final_review: FALSE (draft). Do NOT flip in this run — the PM routes this
  entry to packaging now and the flip is a separate step after the artifacts
  are prepared and pushed.

## Frozen metric (filed before the run, unchanged by the rework)

- Three-way accuracy >= 85%.
- Evidence-span precision >= 80%.
- False-alarm rate on MATCH cases <= 10%.
- All three conditions must hold. Parse-fail rate >5% is a defect, not a pass.
- Eval N=100 per seed, seeds 617/618/619, temp 0.2. Output contract:
  `VERDICT: MATCH|OMISSION|FABRICATION` + `EVIDENCE: L3, L5`.

## Numbers (MEASURED, B200 box 2 GPU 3, seeds 617/618/619)

| seed | acc | span prec | span rec | false-alarm | parse-fail | ev-missing | MATCH | OMISSION | FABRICATION | wall |
|---|---|---|---|---|---|---|---|---|---|---|
| 617 | 1.0000 | 0.9350 | 0.9350 | 0.0000 (0/40) | 0.0000 | 0.0000 | 1.00 | 1.00 | 1.00 | 96-102 s |
| 618 | 1.0000 | 0.9350 | 0.9350 | 0.0000 (0/40) | 0.0000 | 0.0000 | 1.00 | 1.00 | 1.00 | 100-102 s |
| 619 | 1.0000 | 0.9350 | 0.9350 | 0.0000 (0/40) | 0.0000 | 0.0000 | 1.00 | 1.00 | 1.00 | 98-104 s |
| **mean** | **1.0000** | **0.9350** | **0.9350** | **0.0000** | **0.0000** | **0.0000** | **1.0000** | **1.0000** | **1.0000** | **~100 s** |

Confusion (every seed): perfect diagonal — MATCH 40/40, OMISSION 30/30,
FABRICATION 30/30, zero UNPARSEABLE. Outputs identical across seeds.
Base (round 1, re-used — the eval did not change): acc 0.37, span precision
0.4062, span recall 0.5467, false-alarm 0.10 (4/40), parse-fail 0.31,
per-class MATCH 0.90 / OMISSION 0.0 / FABRICATION 0.033.
Deltas (mean): accuracy +63.00 pp, span precision +52.88 pp,
false-alarm -10.00 pp.
Frozen bar: accuracy 100.00% >= 85% PASS (+15.00 pp); span precision 93.50%
>= 80% PASS (+13.50 pp); false-alarm 0.00% <= 10% PASS (-10.00 pp).
Round 1 (for context, NOT submitted): tuned acc 77.67%, span precision
77.83%, false-alarm 50.83% — FAIL. MATCH accuracy 0.4917 in round 1.

## Rework change (the one authorized rework round — nothing else changed)

- Diagnosis (round 1): the tuned model over-calls OMISSION on gold MATCH rows
  (22/21/18 of 40 per seed; false-alarm 50.83% vs bar <=10%). MATCH accuracy
  0.4917 while OMISSION is 0.9333 and FABRICATION is 1.0 — a
  decision-threshold/bias issue, not data volume. The train data HAS the
  contrast: 89 template+task keys, 77 with more than one label (minimal pairs).
- Intervention: rebalance toward MATCH discrimination by duplication (the #15
  precedent: upweighting by duplication, no new data, no generator change).
  Each MATCH train row appears 3x (original + 2 extra copies); OMISSION and
  FABRICATION rows appear once.
- New training mix (720 rows, from scripts/build_rework_train.py, deterministic
  shuffle seed 617): MATCH 480 / OMISSION 120 / FABRICATION 120
  (was MATCH 160 / OMISSION 120 / FABRICATION 120).
- Epochs: 1.0 -> 2.0 (86 total steps: 720 x 0.95 = 684 rows / 16 = 43 steps/epoch).
- Frozen (unchanged): metric, base model + revision, eval, LoRA r64/a128,
  eff. batch 16 (2 x 8), lr 1e-4 cosine, warmup 3, max_length 1024, packing
  false, bf16, seed 617, test_size 0.05, LoRA regex (verified final),
  assistant marker `<start_of_turn>model`.
- Result: MATCH accuracy 0.4917 -> 1.0000 (40/40 every seed); OMISSION 0.9333
  -> 1.0000 and FABRICATION 1.0000 -> 1.0000 — no trade-off cost.
- No third training run. This was the one authorized rework round, and it landed.

## Adapter (submittable artifact — the REWORK adapter, not round 1)

- checkpoints/sra-gemma-3-4b-rework/checkpoint-86/adapter_model.safetensors,
  238,491,616 B, SHA256
  ecf05ca204f9ca8e94f31435917a1be0fee595812f2311a87d48fcac19abdecf
  (recomputed independently by Chancellor AND Chamberlain on the box — matches
  exactly; workspace copy verified 24/24 files, 6/6 hashes).
- adapter_config.json: r=64, lora_alpha=128, base google/gemma-3-4b-it,
  revision 093f9f388b31de276ce2de164bdc2081324b9767 (pinned), target_modules
  the staged Gemma regex, task_type CAUSAL_LM.
- Distinct from round-1 adapter checkpoint-24 (SHA256
  f3d7b7687abe590059a3da129d6137a122e38d6963f6d83693ed32160f20bcba,
  same byte size, different hash). The original FAIL is untouched: round-1
  adapter and original prediction files remain in their original paths.
- HF publication: NOT DONE. Repo IAmGodIAm/sra-auditor-gemma-3-4b-rework
  does not exist yet. HF write scope NOT VERIFIED; no write attempted.

## Recipe

configs/sra-gemma-3-4b-sft-rework.yaml (in-branch:
projects/sra-auditor/sra-gemma-3-4b-sft-rework.yaml), a Halo SFT config
ported from the proven ft-mistral judge recipe. Trained via the whitehalo
launcher (Halo 1.3.0): `HF_HUB_OFFLINE=1 ./venv-whitehalo/bin/whitehalo
launch sft configs/sra-gemma-3-4b-sft-rework.yaml --gpus 3 --scratch
<lane>/scratch --mount <lane>:/ck --env HF_HUB_OFFLINE=1`.
Training: 86/86 steps, 200.2 s wall, 6.832 samples/s, train_loss 0.179
(first steps ~6 -> final ~0.0002; mean_token_accuracy 1.0 by step ~78).

## Data

- Rework train: 720 rows (MATCH 480 / OMISSION 120 / FABRICATION 120),
  sha256 280ba9e9d6f94f56a149fb8d6fcaf0ded0d77e5ecd7c183a3e02a493c48a5b10,
  local only (NOT on HF). Built by scripts/build_rework_train.py.
- Round-1 train: 400 rows (MATCH 160 / OMISSION 120 / FABRICATION 120),
  sha256 944da70d16db2ed0bd607dcd43443d50948a0cfc5ef721f8052a6664bab75adf.
- Eval: 100 rows (MATCH 40 / OMISSION 30 / FABRICATION 30),
  sha256 6efb6273aacfbe103d4abbd882d5837156067b33b415c92f84e527c73413f9c4,
  matches the frozen manifest exactly. Generator: scripts/generate_dataset.py
  (seeds train 6001 / eval 7001; byte-identical on re-run).
- Eval prompts: prompts/prompts.jsonl, sha256
  c3ac9237d88654dc0431f46d997105ee474744e876c4d96d75b28c2875a2ed4c,
  built by scripts/build_prompts.py with the pinned system prompt v1.
- Eval driver: scripts/infer_sra.py (max_new_tokens 256, do_sample,
  temperature 0.2, top_p 0.95) + scripts/score_eval.py.

## Verification (both sign-offs in hand)

- Chancellor: PASS (fresh recount written from scratch, line-based parsing, no
  shared code — CHANCELLOR-RECOUNT-ALL-MATCH, exit 0, all 3 seeds; lane's
  recount_rework.py also ALL-MATCH; adapter SHA recomputed; gold file
  re-verified against the frozen manifest).
- Chamberlain: PASS (independent re-run, box 2 GPU 3, verified free firsthand,
  claimed 07:53:17 UTC, released 08:00:47 UTC; all three seeds rc=0, 96/102/98 s;
  numbers identical to Chancellor's on every seed; raw model generations
  BYTE-IDENTICAL to the rework lane's raw files on all three seeds, SHA256
  036bb6ac03900a60835fb04b6387671f939bacf490da547853b4585e70cc819f; parsed
  `output` fields identical on all three seeds — parsed .jsonl files differ
  byte-wise only in per-run `latency_s` fields; three implementations agree:
  lane scorer, Chamberlain fresh recount, lane recount_rework.py — all ALL-MATCH).
- Chamberlain prediction files (local copies, 16/16 present, 7/7 SHA256s match
  the box): runs/chamberlain-rework-617.jsonl (598ad469...eb6e9),
  runs/chamberlain-rework-618.jsonl (4a7496d2...4177),
  runs/chamberlain-rework-619.jsonl (ec409ce8...9e24),
  runs/chamberlain-rework-*.raw.jsonl (x3, 036bb6ac...819f),
  scores/chamberlain-rework.json (e85bc907...2e0e7).
- Audit-log receipt: OWED, not appended (Chancellor findings §7 — the driver
  lives on box 1, /home/ubuntu/chancellor-venv/bin/python
  halo-chancellor-driver.py; the workspace has no chancellor package and no
  recon17 lane graph). Bookkeeping, not re-verification; does not gate the
  Chamberlain PASS. A Chamberlain receipt can be appended in the same box-side pass.

## Caveats (in the writeup, not hidden)

1. THE EVAL IS SATURATED. 100/100 on all three seeds, in both the rework run
   and the independent re-run. The frozen bar is met with maximum margin, but
   the 100-row eval no longer discriminates beyond the bar — the number is a
   ceiling. A harder eval would be needed to rank this entry against other
   perfect scorers. That is a future-eval question, not a bar question.
2. SPAN PRECISION IS 0.935, NOT 1.0. Every verdict is right, but the cited
   evidence spans are imperfect on some rows (93.5% of predicted spans correct).
   The bar is >=80% — passed with 13.5 pp margin.

## Role distinction (must state in the submission)

Chancellor renders 5-verdict governance judgments on an action; this auditor
does one thing — check a self-report against its action log and cite the
contradicting log lines. Different input, different output, different metric.

## Open gates before final_review can flip

1. PM approval to flip (explicit: do NOT flip in this run).
2. HF adapter upload to IAmGodIAm/sra-auditor-gemma-3-4b-rework + make public
   (needs the HF write-scope gate cleared first).
3. HF dataset upload (rework train 720 rows + eval 100 rows) + make public.
4. Writeup publication (content prepared in staging WRITEUP.md; needs a public
   HF Space or Lovable URL).
5. X post (finetune.post) with a link to the writeup.
6. Entry code in-branch (projects/sra-auditor/: recipe, infer_sra.py,
   score_eval.py, generate_dataset.py, build_rework_train.py, run_eval.sh,
   data/sra-eval-v1.jsonl, prompts/).
7. Chancellor (+ Chamberlain) audit-log receipt append, box-side (bookkeeping).
