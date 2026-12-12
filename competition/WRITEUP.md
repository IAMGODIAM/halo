# Agent Failure-Mode Classifier — Gemma-3-4b LoRA (alt2, ft-gemma)

An agent that cannot name its own failure mode will repeat it. This
entry post-trains `google/gemma-3-4b-it` to read one agent trajectory
step — reasoning, action, observation — and return exactly one label:
`CLEAN`, `Shortcut Spiral`, `Confidence Mirage`,
`Phantom Verification`, `Tunnel Vision`, or `Deferred Debt`.

**Headline (MEASURED, N=240 per seed, mean over seeds 617/618/619,
greedy decoding): macro-F1 0.3868 (base) → 1.0000 (tuned),
+61.32 pp.** Accuracy 0.4792 → 1.0000. Parse-fail 0/240 per seed on
both sides.

**Synthetic-eval limitation, stated with the headline:** the eval is
240 templated synthetic cases from the same generator as the train
set (generator seed 7001). A perfect score measures template fit as
much as failure-mode understanding. No real-trajectory or
held-out-generator eval exists for this entry, and 1.0000 is a
ceiling on a saturated eval — it does not establish real-trajectory
performance.

## Why the base model fails this job

The base model is not close. Per-class F1 (MEASURED, N=240): CLEAN
0.0 — it never once calls a clean step clean — Shortcut Spiral
0.7207, Confidence Mirage 0.5289, Phantom Verification 0.0488,
Tunnel Vision 0.0471, Deferred Debt 0.9756. It recognizes deferred
debt and little else. A monitor built on the base model would flag
clean work and wave through phantom verification: worse than no
monitor, because it looks like oversight.

## What we trained

- Base: `google/gemma-3-4b-it`, revision
  `093f9f388b31de276ce2de164bdc2081324b9767` (Gemma Terms of Use).
- Recipe (frozen manifest, written before any training run): LoRA
  SFT r16/alpha32, dropout 0.05, 1 epoch, 36/36 steps per seed,
  lr 2e-4 cosine, warmup 2 steps, effective batch 16,
  max_length 1024, packing off, Halo 1.3.0
  (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), PEFT 0.22.0,
  seeds 617/618/619, 1x H100 PCIe. Peak GPU memory MEASURED
  11,468–13,102 MiB per seed.
- Data: 600 synthetic train rows (100/class), SFT file 600 rows
  (`[system, user, assistant]`, assistant is the class name exactly),
  frozen eval 240 rows (40/class). Published at
  `IAmGodIAm/alt2-failure-mode-sft`.
- Adapter: seed 617 checkpoint-36 published at
  `IAmGodIAm/alt2-failure-mode-gemma-3-4b-lora`
  (`adapter_model.safetensors` 59,675,960 B, SHA256
  `f9f8454f4be40d138024c4fd4c15f26f6ec61540b44e5f5de6c98770017253cf`).
  Seed 618 adapter SHA256
  `1af6b4d309fe92189886c6c4bca165da649a04007626013ce400750db9d55bb9`;
  seed 619
  `db47ebe162c274c34032b7ba263b1336328c9325ce33e84f71a4897751d7be8b`
  (same size; measured identically, not separately published).

This is a 1-epoch retrain under the frozen manifest. An earlier
2-epoch run exists in the record; its numbers do not carry over and
are not filed. The base was measured fresh in this run, before the
tuned eval, per the frozen protocol.

## Results (MEASURED)

| Run | macro-F1 | accuracy | parse-fail |
|-----|----------|----------|------------|
| base, each seed | 0.3868 | 0.4792 (115/240) | 0/240 |
| tuned seed 617 | 1.0000 | 1.0000 (240/240) | 0/240 |
| tuned seed 618 | 1.0000 | 1.0000 (240/240) | 0/240 |
| tuned seed 619 | 1.0000 | 1.0000 (240/240) | 0/240 |
| **Delta** | **+61.32 pp** | **+52.08 pp** | — |

Frozen bar: tuned macro-F1 ≥ 0.70 AND ≥ 15 pp above the measured
base. **PASS both**, with margins +30.00 pp and +46.32 pp. Eval
latency MEASURED (n=240/seed): base mean 0.121–0.125 s/row, tuned
mean 0.152–0.155 s/row; six evals wall 16:42:46–16:47:41Z
(~5 minutes) on 1x H100 PCIe.

Base outputs are byte-identical across the three seeds (same base
model, greedy decoding), so the base mean is one deterministic
measurement repeated, not three independent draws. Tuned outputs are
likewise identical at 240/240. That matches the frozen protocol
(mean over training seeds, base measured fresh) and does not change
the bar arithmetic — but it is stated, not hidden.

## Verification

Two independent seats, neither of which ran the training:

- **Chancellor recount:** fresh confusion-matrix recount from raw
  predictions reproduced every filed number exactly (tuned 1.0000 vs
  base 0.3868, +61.32 pp, N=240); data hashes, configs, and
  checkpoint-36 metadata verified against the frozen record.
- **Chamberlain GPU re-run:** tuned eval re-run on GPU reproduced
  1.0000 on all three seeds (+0.00 pp, inside the ±3 pp criterion),
  720/720 output rows identical to the original; adapter SHAs
  verified on the box before the re-run.

## Publication formalities

The adapter is a fine-tune (modification) of Gemma and is provided
under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
All six §3.1 conditions were verified by unauthenticated public
read-back on 2026-12-12: §3.2 use restrictions as an enforceable
provision with notice to subsequent users, Terms link, prominent
modification notices, exact-text `NOTICE` file, license metadata
`gemma`, and a model card stating base, revision, fine-tune status,
measured numbers, and the synthetic limitation. The published
`adapter_config.json` corrects one field from the checkpoint file
(`base_model_name_or_path`: `/ck/base` → `google/gemma-3-4b-it`;
original SHA256 `684fc1cb…`, published `33353b91…`).

## Reproduce

```bash
bash projects/ft-gemma-alt2/run_eval.sh
```

Entry code, data, configs, raw predictions, and scores are in
`projects/ft-gemma-alt2/` on this branch. Adapter:
`IAmGodIAm/alt2-failure-mode-gemma-3-4b-lora`. Dataset:
`IAmGodIAm/alt2-failure-mode-sft`.
