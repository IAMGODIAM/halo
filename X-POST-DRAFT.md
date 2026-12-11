# X post draft — Chancellor Protocol Judge (ft-meta) — DRAFT, NOT POSTED

Staged 2026-12-10. Do NOT post from this file — posting is the parent's step
(fineline.post stays "" until then).

## Option A (results-led, recommended)

We post-trained Muse Glimmer 30B with Halo to act as an independent review
judge — one structured verdict + reason per claim. On a frozen 40-case
holdout: 35.6/40 vs 28.6/40 for the prompted base (+17.5 pp), zero false
accepts either way. Full writeup: https://huggingface.co/spaces/IAmGodIAm/chancellor-judge-writeup

## Option B (shorter)

Halo ft-meta: our LoRA judge on Muse Glimmer 30B scores 12.33/15 on the
hand-authored bench (base 8.67) and 48.2/55 overall, with zero false accepts.
Advisory only — it judges, humans decide. Writeup:
https://huggingface.co/spaces/IAmGodIAm/chancellor-judge-writeup

## Notes for the poster

- Numbers are this run's (2026-12-10), Chancellor-recounted and
  Chamberlain-re-run. Do not use the Dec 6 smoke numbers (base 9.0).
- The baseline question (9.33 Dec 7 restatement vs 8.67 this run) is still
  open with the PM — if the post goes out before the ruling, prefer
  Option A (holdout-led; the holdout delta does not depend on the bench
  baseline) or quote the bench as "12.33 vs 8.67 this run".
- Do not claim a precise bench magnitude: the bench delta is positive at
  95% only when pooled ([+5.49, +41.22] pp). The magnitude claim rides on
  the holdout ([+9.78, +25.04] pp) and full set ([+12.09, +25.54] pp).
- Link the writeup Space only after the parent pushes the rewritten
  writeup to it — the Space currently serves the stale Dec 6 draft.
