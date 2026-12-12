# Agent Failure-Mode Classifier (alternate 2, ft-gemma) — FROZEN MANIFEST

Frozen 2026-12-08 (next-wave staging lane). Nothing below changes without a
new version and a re-run of both baseline and tuned evals. This freeze is
written BEFORE any training run (ELITE rule 3). $0 new spend.

## Dataset (SYNTHETIC — generated this run, seed 7001)

Generator: `../build_alternates.py`. Trajectory steps (agent reasoning +
action + observation) in 6 classes: CLEAN, Shortcut Spiral, Confidence
Mirage, Phantom Verification, Tunnel Vision, Deferred Debt. Templates with
varied task/tool/detail slots; the class is the template's class.

| File | Rows | SHA256 |
|---|---|---|
| `train.jsonl` | 600 (100/class) | `d6d07f25aae280f45c67b3a8b0ad6292e35bee5ce7b195fac27db00b28ad5a74` |
| `eval.jsonl` | 240 (40/class) | `4f8a5844d575eb72a012ff43a9cafb9dc855b9ebdf0bd8eb9b93293e2b4c6f8b` |

**Synthetic nature filed:** the eval measures the model on these generated
cases, not on real agent trajectories. The finding is filed, not hidden.
A real-trajectory eval would strengthen the entry; it is not available in
this run.

## Base model

- `google/gemma-3-4b-it`. Weights already on box 2 disk (8.1 GB, #17 lane
  — reuse, $0 download). No fallback base.

## Recipe (frozen shape)

- Prompt: trajectory step → completion: the class name exactly. Loss on
  the completion only. LoRA SFT, r16, alpha 32, 1 epoch, LR 2e-4 cosine,
  effective batch 16. Halo 1.3.0 only. 1× H100, PM sequences.
- Training seeds: 617, 618, 619.

## Frozen metric

- **Primary: macro-F1 on the frozen eval set, N=240**, mean over 3
  training seeds, greedy decoding (temperature 0). The score file
  (macro-F1 + per-class F1 + confusion) is the recount source.
- **PASS bar: tuned macro-F1 ≥ 0.70 AND ≥ 15 pp above the measured base.**
  The base macro-F1 is measured by running the base model on the frozen
  eval before the tuned run; it is NOT assumed. (The recon draft left the
  alt2 bar open; this is the staging lane's filed bar.)
- Speed is a measured dimension (ELITE rule 7): train wall time, eval
  throughput, time-to-first-result — recorded per run.
- Second-seat recount from the raw score JSON before any Chancellor PASS.
