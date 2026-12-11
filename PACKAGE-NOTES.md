# Package notes — halo-push-staging-judge (staged 2026-12-10, NOT pushed)

Stage only. No push to IAMGODIAM/halo, no final_review flip, no X post, no
Space push. The flip payload waits on the parent.

## What is staged here

- `competition/submission.yaml` — live manifest from fork branch `work`
  (HEAD 3340d9f719389daca69320f86f1103d576f05faf, pulled from the box
  checkout firsthand) with the §8 corrections APPLIED as a staged copy.
  Branch in the staged yaml: **ft-meta** (per the Judge brief; the draft
  already exists on fork branch `work`, final_review: false — no new branch
  name invented).
- `competition/SUBMISSION.md` — corrected copy carrying the measured
  results (live copy re-read firsthand: 44 lines, stale "Result: Not yet
  measured").
- `WRITEUP.md` — REWRITTEN writeup from this run's numbers (the Space draft
  is stale Dec 6: base 9.0, no holdout/intervals/overlap/disclosure).
  Do NOT push it to the Space — the Space push is the parent's step.
- `X-POST-DRAFT.md` — draft only, NOT posted (parent's step).
- `projects/chancellor/` — infer.py, run_eval.sh, bench.py, dataset.py,
  fit/run_epoch.sh, data/ (eval.jsonl bench 15, eval55.jsonl gold 55,
  holdout.jsonl frozen 40, train.jsonl 600, dev.jsonl 40), all pulled
  read-only from the box checkout via scp.
- `runs/eval55/` — this run's 20 verdict files + 10 run logs, copied from
  the box `/home/ubuntu/eval55-scratch/out/` (primary, box-side), plus
  judge-score-eval55.json and the eval55 driver log.
- `runs/bench15/` — the bench15 leg's 20 verdict files, score, and driver
  log, from the verified backup packet
  (`hidden_files/halo-expansion-judge-packet-2026-12-10/`), because the box
  /tmp copy was lost to a service-restart /tmp wipe (see provenance note).
- `runs/verification-summary.md` — the Judge lane's summary of the true
  numbers (the packet the Chancellor and Chamberlain verified firsthand).

Package size: ~1.4 MB (limit ~3.5 MB for a future single push). No weights
on the local board — SHA256s, configs, logs, predictions, metadata only.

## submission.yaml fields as staged

- track: ft-meta; base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47
- run.minutes: **44** — derivation: `run_eval.sh` runs 6 legs (seeds
  617–619 × base+tuned); measured per-run walls base 12m30s/12m36s/12m39s
  + tuned 2m08s/2m06s/2m15s = 44m14s ≈ 44 min (live manifest's 10 was wrong).
- result.baseline: **8.67**; result.value: 12.33; repeats: 3; seed: 617. (PM ruling 2026-12-10: file this run's measured baseline; Dec 7's 9.33 stays disclosed as the Dec 7 figure — see below.)
- result.points: **[{label: "seed 617", baseline: 9, value: 12}, {label: "seed 618", baseline: 8, value: 12}, {label: "seed 619", baseline: 9, value: 13}]** — per-seed bench counts (cases exact of 15), this run, seeds 617–619. Unit "cases exact of 15" agrees. Gate-2 CLOSED per PM ruling 2026-12-10.
- finetune.command: `bash projects/chancellor/fit/run_epoch.sh` (confirmed
  + smoke-tested on the box: 2-step smoke, RUN-EPOCH RESULT
  verdict=EPOCH_COMPLETE_ADAPTER_VERIFIED).
- finetune.post: `""` (stays empty; X post is the parent's step).
- final_review: **false**.
- agents: `[{name: "Muse (Sarah)", model: "Muse Spark 1.3"}]` — carried
  verbatim from the live manifest. NOTE: the staging task named an "exact
  4-agent team line", but no 4-agent team line exists anywhere in the
  record searched (Judge brief, Judge completion, Chancellor verdict,
  Chamberlain verdict, staging record, staging synthesis, WRITEUP-DRAFT,
  SUBMISSION-PACKET). No team line was invented. PM ruling 2026-12-10:
  leave the live manifest's line verbatim; do NOT invent a 4-agent line;
  the question stays open for the flip.
- Adapter SHA corrected: the live manifest's notes line carries the
  transposed SHA (`…e0db64a0…`); staged notes carry the true SHA
  `3c152205dbfd306bc3eab947e0db6a40adedc55e2dd938ebf222a070d652da0d`
  (verified on the box by sha256sum of the adapter safetensors, and
  re-verified by Chamberlain before his re-run).

## Baseline question (RULED — PM ruling 2026-12-10)

Staged baseline is **8.67** — this run's measured base bench mean (base bench
9/8/9, seeds 617–619). The PM ruling: file this run's measured baseline;
Dec 7's restatement **9.33** (base bench 8/11/9, mean 9.3333, verified by the
Chancellor's own Dec 7 recount) stays disclosed in the writeup and notes as
the Dec 7 figure — it is a Dec 7 fact, not this run's fact, and filing it as
this run's baseline would misstate the measurement. The frozen bar passes
under either value (12.33 > 9.33 and 12.33 > 8.67). The two-run pooled base
bench mean is 9.0.

## Missed-accepts convention (recorded, filing numbers unchanged)

The packet's score file reported base missed_accepts **0 per seed** under the
**parseable-only convention**: missed = parseable prediction on a gold-ACCEPT
case with pred != ACCEPT_VERIFIED. Invalid rows are counted as invalid, not
as missed. Invalid-inclusive, base failed to produce any verdict on **12
gold-ACCEPT rows (3/2/3/2/2 per seed)** — all bare `{"id": ...}` rows landing
on gold-ACCEPT ids (hold-05/10/15/20/25/30/35/40, aud-05, book-05, press-05).
Tuned missed accepts are 1 per seed under either convention (the same aud-05
REWORK miss). Exact counts, false accepts, invalid counts, and the headline
delta are unaffected. Do not read the base missed_accepts 0 cell as "base
never failed to accept" — base failed to produce any verdict at all on 12
gold-ACCEPT rows across the 5 seeds.

**Correction applied (PM ruling 2026-12-10 — one-line correction in the score
file at flip):** the staged score files were corrected to the
invalid-inclusive counts, recomputed firsthand from the staged verdict files
against the gold (gold ACCEPT ids: aud-05, book-05, press-05, hold-05/10/15/
20/25/30/35/40; parseable wrong-decision on gold-ACCEPT = 0 every seed, so
the correction is purely the invalid rows):
- `runs/eval55/judge-score-eval55.json`: `base_total_missed_accepts` 0 → **12**;
  per-seed totals 3/2/3/2/2 (617: hold-15/35/40; 618: hold-10/40; 619:
  hold-15/35/40; 620: aud-05 + hold-40; 621: hold-15/40); per-subset
  eval15 0/0/0/1/0, holdout40 3/2/3/1/2. Tuned fields untouched (tuned
  invalid = 0, so tuned missed is identical under either convention).
- `runs/bench15/judge-score.json` (same class of defect, that leg's own
  runs): `base_total_missed_accepts` 0 → **5**; per-seed 1 (aud-05 every
  seed, all 5 seeds). Holdout40 block untouched (that leg ran 15 cases only).
- No filing number changes: exact counts, false accepts, invalid counts, and
  the headline delta are unaffected. The backup packet
  (`hidden_files/halo-expansion-judge-packet-2026-12-10/`) keeps the
  ORIGINAL score files (0s) — the staged files are the corrected ones; the
  only difference between staged and backup score files is this correction.

## Intervals (method)

- Per-seed Wilson 95% intervals (z=1.96), computed in Python from the
  verified cells, carried in WRITEUP.md beside every headline number.
- Headline deltas carry the Chancellor's Newcombe intervals, EXPLICITLY
  LABELED pooled-across-seeds: bench [+5.49, +41.22] pp; holdout
  [+9.78, +25.04] pp; full-55 [+12.09, +25.54] pp. Pooled-across-seeds
  counts are repeats, not independent evidence — the per-seed interval
  governs. The bench delta is positive at 95% only when pooled; the
  magnitude claim rides on the holdout and full set.
- The Dec 7 holdout interval [+12.76, +33.33] pp is NOT carried as this
  run's interval: the Chancellor could NOT reproduce it under the method
  that reproduces the Dec 7 full-55 interval exactly (same-method result
  [16.40, 32.25]). It is a Dec 7 figure with unstated method.

## Overlap

0 exact / 55; max token-set Jaccard 0.222 under word-token tokenization
(`[a-z0-9]+` tokens on full-row JSON text; max at book-01), 0.105 under
whitespace-split tokenization; 0 rows ≥ 0.90, 0 rows in 0.70–0.90. Gate
passes under either tokenization. The tokenizer is stated in the writeup
because the two readings differ.

## Provenance / recovery note (2026-12-10 ~12:00 EST)

A runtime restart wiped the local /tmp mid-staging (including the first
staging pull and the local verification packet). Recovery, all verified by
hash:
- Project/manifest files were re-pulled from the box checkout via scp;
  data hashes re-match the staging record exactly (eval55 19d51d84…,
  eval f6df6fc8…, train 83667356…, dev 28364712…, holdout 06ae4ca2…).
- Eval55 run outputs were re-pulled from the box-side primary
  `/home/ubuntu/eval55-scratch/out/`; all 20 verdict files hash-match the
  surviving backup packet
  (`hidden_files/halo-expansion-judge-packet-2026-12-10/raw/`) exactly.
- Bench15 run outputs come from that backup packet (the box /tmp copy was
  lost to an earlier service-restart /tmp wipe on the box). The Chancellor
  and Chamberlain both verified that packet firsthand before the wipe.
- No file was regenerated; nothing was re-run for this package.

## Open gates (NAMED, not closed)

1. **Gate-6 GitHub App check** — STILL UNVERIFIED.
2. **Dec 7 holdout interval [+12.76, +33.33] pp** — not reproduced; not
   carried as this run's interval.
3. **X post** — parent's step (draft staged, not posted).
4. **Writeup rewrite + Space push** — rewrite staged here; the Space push
   is the parent's step (Space still serves the stale Dec 6 draft).
5. **"Exact 4-agent team line"** — no such line found in the record
   searched (see submission.yaml fields above); PM ruling 2026-12-10: leave
   the live manifest's line verbatim, do NOT invent a 4-agent line; the
   question stays open for the flip.

## Gates closed by PM ruling 2026-12-10

- **Gate-2** (`result.points: []`) — CLOSED: filled with the per-seed bench
  counts (617 {9, 12}, 618 {8, 12}, 619 {9, 13}), unit "cases exact of 15"
  agrees.
- **Baseline 9.33 vs 8.67** — CLOSED: file this run's measured 8.67; Dec 7's
  9.33 stays disclosed as the Dec 7 figure.

## Verification chain (complete)

- Chancellor PASS — `hidden_files/halo-expansion-judge-chancellor-2026-12-10.md`
  (every cell REPRODUCED, headline arithmetic REPRODUCED, intervals
  recomputed, frozen bar PASS).
- Chamberlain PASS — `hidden_files/halo-expansion-judge-chamberlain-2026-12-10.md`
  (0 per-id diffs on all 5 seeds, 0.00 pp deviation, overlap reproduced,
  headline-delta HOLDS, frozen bar PASS).
- Judge run — `hidden_files/halo-expansion-judge-completion-2026-12-10.md`.
- Staging record — `hidden_files/halo-staging-judge-2026-12-09.md` (§6, §8).
