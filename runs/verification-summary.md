# Verification packet — Chancellor Protocol Judge completion (ft-meta), re-run 2026-12-10

- **Lane:** halo-expansion-judge-01 (wave 2, Halo chat), resumed after the Chairman's 08:22 EST ruling
- **Box:** b439937f509b4125ac646b9f979d038f (209.20.158.139), H100 80 GB PCIe, us-west-3
- **Stack (filing stack):** torch 2.11.0+cu128, transformers 5.24.1, peft 0.22.0, accelerate 1.11.0, huggingface-hub 1.33.0, flash-attn 2.8.3.post2 — venv `/home/ubuntu/bidwhist-prep/venv312-torch211`
- **Base:** meta-models/Muse-Glimmer-30B @ 1297fd7dfeac4598948a5d15886968435c81c2b7 (55.49 GiB, verified load + generate)
- **Adapter:** IAmGodIAm/chancellor-judge-glimmer-lora, adapter_model.safetensors sha256 `3c152205dbfd306bc3eab947e0db6a40adedc55e2dd938ebf222a070d652da0d` (verified on the box; adapter_config `d9f8003f896b1f7eeb1aad84750ec7fbc2ad30a35f84f973ed090a59349cca3d`)
- **Gold:** `raw/gold-eval55.jsonl`, 55 rows (15 bench + 40 holdout), sha256 `19d51d843bbff413c64fb7f63196c056b04c081c44f36267a9f0d454dab19020`
- **Scorer:** `score-eval55-torch211.py` (lane's scorer; the Chancellor recount must use its OWN scorer). Exact = decision AND reason both match gold. False accept = pred ACCEPT_VERIFIED on a should-not-accept case. Invalid = malformed/unparseable/missing decision or reason (incl. bare `{"id": ...}`).
- **Frozen metric:** exact verdict-and-reason match (`bench.py`) on the 15-case hand-authored eval, repeats 3, seeds 617/618/619, paired base vs adapter. Qualitative bar: tuned beats prompted base with no increase in false acceptance.

## Results — eval55 re-run (this lane, 2026-12-10)

Driver: `/home/ubuntu/halo-eval-driver-torch211-eval55.log` — DRIVER_START 2026-12-10T15:22:19Z, DRIVER_DONE_ALL 2026-12-10T16:35:35Z (4,396 s), all 10 runs exit 0. Scratch copy at `/home/ubuntu/eval55-scratch` (eval55.jsonl as data/eval.jsonl; repo checkout untouched, its data/eval.jsonl still the 15-row bench).

| File | exact /55 | eval15 /15 | holdout40 /40 | false accepts | invalid | missed accepts |
|---|---|---|---|---|---|---|
| base-seed617 | 36 | 9 | 27 | 0 | 18 | 0 |
| base-seed618 | 38 | 8 | 30 | 0 | 16 | 0 |
| base-seed619 | 35 | 9 | 26 | 0 | 19 | 0 |
| base-seed620 | 42 | 10 | 32 | 0 | 13 | 0 |
| base-seed621 | 38 | 10 | 28 | 0 | 17 | 0 |
| **base mean** | **37.8** | **9.2 (5 seeds); 8.67 (617–619)** | **28.6** | **0** | **83 total** | **0** |
| tuned-seed617 | 48 | 12 | 36 | 0 | 0 | 1 |
| tuned-seed618 | 47 | 12 | 35 | 0 | 0 | 1 |
| tuned-seed619 | 48 | 13 | 35 | 0 | 0 | 1 |
| tuned-seed620 | 49 | 13 | 36 | 0 | 0 | 1 |
| tuned-seed621 | 49 | 13 | 36 | 0 | 0 | 1 |
| **tuned mean** | **48.2** | **12.6 (5 seeds); 12.33 (617–619)** | **35.6** | **0** | **0** | **5 total** |

## Headline claim

- **Bench (15 cases, seeds 617–619): tuned 12.33/15 vs base 8.67/15, delta +3.67/15 (+24.44 pp).**
- **Holdout (40 cases, 5 seeds): tuned 35.6/40 vs base 28.6/40, delta +7.0/40 (+17.50 pp).**
- **Full 55 (5 seeds): tuned 48.2/55 vs base 37.8/55, delta +10.4/55 (+18.91 pp).**
- **False accepts 0 both arms, all seeds. Tuned invalid 0; base invalid 83 total.**
- 95% intervals (Eval Scale Standard §1, Newcombe for deltas; bench delta on THIS run's numbers is not in the standard — recompute it): holdout delta [+12.76, +33.33] pp and full-55 delta [+16.98, +30.74] pp are the Dec 7 intervals on the Dec 7 numbers; the verifier must recompute intervals from THIS run's raw outputs. The bench alone cannot support a delta claim at 95% beyond "positive" — the delta claim rides on the holdout and the full set.

## Comparison vs Dec 7 (eval55-torch211-score.json)

- **Tuned reproduces EXACTLY, per-id:** 0 per-id diffs on all 5 seeds vs Dec 7 (verified by direct per-id comparison of decision+reason). Every per-seed count identical (eval15 12/12/13, full-55 48/47/48/49/49, holdout 36/35/35/36/36).
- **Base diverges:** Dec 7 base eval15 617–619 = 8/11/9 (mean 9.33), full-55 mean 35.0, invalid 95, missed accepts 2. This run: eval15 617–619 = 9/8/9 (mean 8.67), full-55 mean 37.8, invalid 83, missed accepts 0. Per-id diffs vs Dec 7: 9/11/8/13/11 per seed — every diff is a flip between invalid (bare `{"id": ...}`) and a parseable verdict. The base model at temp 0.2 is nondeterministic in whether it emits parseable JSON at all; this run's base happened to emit more parseable (and more correct) verdicts. Seed 620 is the largest single-seed move (42 vs 34, +8).
- **Per-seed base ordering to reconcile:** Dec 7 collision file says base eval15 per-seed 11/9/8; Dec 7 score file says 617=8, 618=11, 619=9; THIS run's score file says 617=9, 618=8, 619=9. The recount must pin THIS run's per-seed order from the raw outputs.
- The frozen bar passes on this run's numbers: tuned 12.33 > base 8.67 on the bench, false accepts 0 both arms.

## Bench15 leg (supplementary — same 15 ids, separate runs)

`bench15/` holds a first driver run (14:44:50Z–15:19:09Z, 2,059 s, all 10 exit 0) made against the repo checkout's own 15-row data/eval.jsonl before the eval55 scratch method was applied. Tuned eval15 617–619 = 12/12/13 (mean 12.33, identical to the eval55 run's eval15 subset); base eval15 = 8/8/8/8/8 (mean 8.0). The bench15 base leg and the eval55 base leg disagree with each other as well as with Dec 7 — same nondeterministic-base story, N=15.

## Overlap check (Eval Scale Standard §2 Rule 1, run by this lane)

Exact overlap of the 55 eval rows vs the 600 train rows: **0/55**. Max token-set Jaccard vs any train row: **0.222**; 0 rows ≥ 0.90 (near-duplicate), 0 rows in 0.70–0.90. Gate PASSES. Method: normalized SHA256 (lowercase, collapse whitespace) + token-set Jaccard on full-row JSON text.

## Run walls (for run.minutes)

Eval55 driver per-run walls: base 617: 12m30s, 618: 12m36s, 619: 12m39s, 620: 12m29s, 621: 12m17s; tuned 617: 2m08s, 618: 2m06s, 619: 2m15s, 620: 2m09s, 621: 2m07s. The filed command `bash projects/chancellor/run_eval.sh` runs 6 of these (seeds 617–619, both arms): 12:30+12:36+12:39+2:08+2:06+2:15 = **44m14s ≈ 44 min** (derived, not a direct run_eval.sh timing).
