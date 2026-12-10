# Harden — Production-Readiness Auditor (alternate 6, ft-mistral) — FROZEN MANIFEST

Frozen 2026-12-08 (next-wave staging lane). Nothing below changes without a
new version and a re-run of both baseline and tuned evals. This freeze is
written BEFORE any training run (ELITE rule 3). $0 new spend.

## Dataset (SYNTHETIC — generated this run, seed 7001)

Generator: `../build_alternates.py`. Synthetic code samples (a small API
endpoint) labelled with the 4-item production-readiness checklist:
authz, indexes/N+1, rate limit, monitoring. Each sample carries the exact
set of items present (a 4-bit label); all 16 combinations appear equally
(5 per combination in eval, 20 per combination in train).

| File | Rows | SHA256 |
|---|---|---|
| `train.jsonl` | 320 (20 per combination) | `5e1042baf776b63f0a9bc17268a562a11e9b5c540706fe4bec02372af1041a06` |
| `eval.jsonl` | 80 (5 per combination) | `add50c8deb2f23285c3007350473144e4082247f5ab81b86ad0148d303ecc8f9` |

**Synthetic nature filed:** the eval measures the model on these generated
code snippets, not on real AI-built apps. The finding is filed, not hidden.

## Base model

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision
  `fb3313d27dd71163eb24636a1845883489b542f2` (same pinned revision as #09
  and alt5 — open, ungated, fetched by curl). No fallback base.

## Recipe (frozen shape)

- Prompt: code sample → completion: the exact set of checklist items
  present (comma-separated, from authz / indexes / rate_limit /
  monitoring, or "none"). Loss on the completion only. LoRA SFT, r16,
  alpha 32, 1 epoch, LR 2e-4 cosine, effective batch 16. Halo 1.3.0 only.
  1× H100, PM sequences.
- Training seeds: 617, 618, 619.

## Frozen metric

- **Primary: multi-label exact-match on the frozen eval set, N=80** — the
  model must output the exact 4-item checklist set — mean over 3 training
  seeds, greedy decoding (temperature 0). The score file (exact-match +
  per-item F1 + the per-row predictions) is the recount source.
- **PASS bar: tuned exact-match ≥ 0.70 AND ≥ 15 pp above the measured
  base.** The base exact-match is measured by running the base model on
  the frozen eval before the tuned run; it is NOT assumed. (The recon
  draft left the alt6 bar open; this is the staging lane's filed bar.)
- Speed is a measured dimension (ELITE rule 7): train wall time, eval
  throughput, time-to-first-result — recorded per run.
- Second-seat recount from the raw score JSON before any Chancellor PASS.
