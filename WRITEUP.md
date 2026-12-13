# EDEN Stage 5 round 3 — writeup

**Team lead:** @IAmGodIAm
**Track:** ft-nemotron — post-training of nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
**Base model:** nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
**Submission:** LoRA adapter IAmGodIAm/eden-stage5-nemotron-lightning-lora-r3 · dataset IAmGodIAm/eden-stage5-teaching-sft-r3 · code in this branch under projects/eden-stage5/

## What we did and why

EDEN Stage 5 teaches a model a multi-turn teaching skill: over up to 12 turns, the model (the "keeper") must teach a citizen a four-point rubric — name the spring, state its flow, tend without fouling, record the flow — at the right tick, neither too early (before the lesson is received) nor too late (the episode ends untaught). Round 2 had perfectly learned *what* to teach (340/340 all-4 teaches with correct names) but never taught at tick 1: when the lesson had not been received it always chose instead, and its eval points came from late teaches (tick 6+) or never (45/60 episodes never taught). Round 3 attacks exactly that timing defect:

1. **240 new no-lesson groups** — prompts in states where no lesson was ever received, at ticks 2–5, which are more distinguishable from the tick-0 hinge than tick 1 is, so the model can learn "teach without a lesson" where the signal is cleanest.
2. **Generalised expert injection** — the scripted GoodCitizen teach-all-4 is injected into any turn ≥ 1 group with zero teach completions (246 groups: 240/240 at tick 1 plus 6 at turns ≥ 2), never at tick 0.
3. **Fresh LoRA from base** — resuming from round 2's checkpoint is a trap (cosine spent, final LR 3.85e-10); the iteration value is in the data, not warm-started weights.

Scoring stays the frozen ChooseLoop (Option A): a teach-all-4 at the right tick scores ~0.95, a choose scores −0.12, wrong names are penalised. The no-lesson scorer prefix variant (choose-only history instead of GoodCitizen's learn at tick 1) was validated by simulation *before* generation, and a fidelity check proved the scored state matches the prompt state byte-for-byte except one cosmetic trailing newline.

## Method

- **Training:** Halo offline GRPO (DAPO), LoRA r32/alpha64 (attention q/k/v/o + in/out + up/down, plus expert up/down), lr 5e-06 cosine, 180 steps, gradient accumulation 8, max prompt 512 / max completion 6144. 1 GPU (B200), 637.4 s, final train_loss −0.06343. Recipe: projects/eden-stage5/full-offline-grpo-lightning-ep1-lora-round3.yaml (the shipped Halo offline-GRPO recipe for Nemotron 3.5 Lightning, adapted: EP 8 → 1, PEFT on, 180 steps, report_to none). Run it with projects/eden-stage5/run_train.sh.
- **Data:** 1,680 groups (1,440 same-episode + 240 no-lesson), 6,720 completions — 2 from the round-2-tuned model and 2 from the base per group, pinned sampling temp 0.8 / top_p 0.95, deterministic seeds per group. Scored by the frozen grader: 605/1,680 groups with spread (36.0%), 388 ≥ 0.5, mean within-group spread 0.2155 (round 2: 0.1729; round 1: 0.0183 — admissibility-only). Objective mean 0.5744; completed 3,865 / truncated 2,855; inadmissible 416. Generation code: projects/eden-stage5/data-gen/ (build_cf.py → gen_completions.py → score_completions.py / score_completions_nl.py → inject_teach.py). Training episodes (0–279) are disjoint from eval (100–119) and held-out (200–219) by construction.
- **Eval:** frozen paired eval, held-out teaching family (water-node skill, 20 episodes per seed, task_seed 1000), seeds 617/618/619, `--determinism`. The base and the merged-tuned model run on separate vLLM 0.32.0 servers (base GPU 0:8124, tuned GPU 7:8128), identical pinned sampling. The tuned model is served as a merged full model: vLLM 0.32.0 cannot load this EP-expert LoRA adapter (unsupported LoRA weight) and stock PEFT 0.22.0 cannot either (LORA_WITH_EP_EXPERT_LORA is not in its config mapping); the merge (projects/eden-stage5/merge_manual_r3.py, all 116 LoRA deltas applied) folds the adapter into the base. Reproduce with projects/eden-stage5/run_eval.sh.

## Results

**Headline — MEASURED clean-image reproduction (2026-12-13): +0.7667.** MEASURED clean-image reproduction (2026-12-13, exact declared command, fresh clone, 2x H100 80GB, exit 0): mean paired delta +0.7667, N=20 held-out episodes x 3 seeds (617/618/619), per-seed paired deltas +0.75 / +0.775 / +0.775 (raw means: 617 base 0.0125 tuned 0.7625; 618/619 base 0.0 tuned 0.775), determinism 120/120 identical, 0 mismatches. The filed B200 measurement +0.7833 (tuned 0.775 / 0.8125 / 0.7625) was NOT reproduced exactly: reproduced headline is -0.0166 lower; cause NOT MEASURED (cross-hardware H100 vs B200 and --max-num-seqs 256 serve difference are candidate factors, not isolated). Headline value is the reproduced +0.7667; B200 numbers are retained below as the original measurement. Below-minimum N disclosure: N=20 episodes per seed is below the Eval Scale Standard minimum fileable N=30 per seed (standard 80, strong 300); numbers are reported with their N and should be read at that scale.

Original B200 measurement (historical):


| seed | base mean | tuned mean | delta | determinism | tuned completions |
|------|-----------|------------|-------|-------------|-------------------|
| 617 | 0.0 | 0.775 | +0.7750 | 40/40, 0 mismatches | 17/20 |
| 618 | 0.0 | 0.8125 | +0.8125 | 40/40, 0 mismatches | 18/20 |
| 619 | 0.0 | 0.7625 | +0.7625 | 40/40, 0 mismatches | 17/20 |

**Mean paired delta +0.7833 vs round 2's +0.1542 — beats the bar by +0.6291 (5.1×). Wins 3/3. Determinism 120/120 identical, 0 mismatches.** Completions per seed 2/2/2 (round 2) → 17/18/17 (round 3). First-teach tick distribution moved earlier and became near-universal: t3 ×10, t4 ×39, t6 ×3, t7 ×2, t8 ×3, t10 ×1, never 2/60 (round 2: t2 ×1, t6 ×4, t8 ×5, t11 ×5, never 45/60). Second-seat recount MATCH; Chamberlain independent re-run byte-identical (same SHA256s for all three summary.json files and all three eval logs). Config hash b279dc86efd0b54bafe0d72ff01f17704010749ae3c48a65f1394f7e15d10864 frozen across rounds 1–3.

**Honest limit:** the tick-1 gap itself is unclosed — no episode teaches at t1 or t2; the earliest first-teach is t3. Round 3 moved the teach earlier and made it near-universal, but tick-1 teaching was not achieved. That is the gap a future round would aim at.

## How to reproduce

```bash
bash projects/eden-stage5/run_eval.sh   # fetch base + adapter, merge, serve both, eval 3 seeds
bash projects/eden-stage5/run_train.sh  # retrain the adapter from base (180 steps, ~11 min on 1x B200)
```

The eval needs 2 GPUs on one node and ~15 minutes excluding the network-bound base (~62 GB) + adapter (~1.7 GB) downloads. The dataset is IAmGodIAm/eden-stage5-teaching-sft-r3 (1,680 groups, SHA256 ea75742229506bc8f691be73264ebdcbeccfb1221c3f280396a87a3c8d6cee02); the adapter is IAmGodIAm/eden-stage5-nemotron-lightning-lora-r3 (SHA256 408d07522f7907828649be2f089f36e91983156cb6e0ac39e9513c04ef8343dc).

## Third-party materials

- **Base model:** nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 (see Licence below).
- **Framework:** Halo (whitecircle/halo, competition branch, base commit b33183caa566f75af85d7d9d71b53f28ac91bd47) — the offline-GRPO trainer, the vLLM 0.32.0 serving image, and the shipped Nemotron recipe this entry adapts.
- **Eval harness:** the eden-rl package in this branch (projects/eden-stage5/eden_rl/ + scripts/) — our own harness, built for this task family.
- **Data generation models:** the base model itself and the round-2 GRPO-tuned model (local merged model, not published), both served over vLLM.
- No other third-party datasets or models were used. Training prompts are generated from the task configs in this branch; eval episodes are seed-generated from configs/task-teaching-heldout-v1.yaml + configs/splits-v1.yaml.

## Licence

The base model carries the **OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)**. Verified firsthand 2026-12-08: the LICENSE file shipped with the base weights (SHA256 d7c8a9e5d1896d0a9588319cc7b1433e64645ad6d9e55632c30b78d8c038c23b) matches the canonical text at https://openmdw.ai/license/1-1/ verbatim. Its grant: *"permission is hereby granted, free of charge, to deal in the Model Materials without restriction, including under all copyright, patent, database, and trade secret rights included or embodied therein."* There is **no commercial-use restriction, no redistribution restriction, and no restriction on outputs**. Distribution must retain a copy of the agreement and the copyright notices — the adapter repo's README carries both. The trained model is subject to the base licence per Competition Terms §6.2(c), and the base licence permits the §6.3 sublicensable grant to White Circle. The entry code in this branch is separable from Halo and licensed under Apache 2.0 per Terms §6.2(b).

## Platforms used

- **Lambda Cloud (B200):** all training, merging, serving, and evaluation ran on one rented B200 node (halo-grpo-b200-01) — the compute platform for this entry. No other partner platform was used.
- **Hugging Face:** public hosting for the adapter, the dataset, and this writeup's model/dataset links.
- **GitHub:** the public fork holding this submission's code.
