# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: ft-hf-15-rebase

## What changed and why

We added a new project, projects/recon15-verifier, that post-trains Qwen3-4B-Instruct-2507 with a LoRA SFT recipe to act as a tool-failure verifier: given a tool call, its result, and a claimed failure, it returns one verdict (TRUST / RETRY / ABSTAIN / SWITCH-TOOL) with a reason, and never invents a failure that did not happen. The training data is synthetic and template-generated (840 train rows: 600 unique rows with stale_data/partial_data upweighted 3x by duplication), produced by projects/recon15-verifier/generate_dataset.py. A paired evaluator (generate_predictions.py + eval.py, driven by run_eval_rebase.sh) scores the base model and the adapter on a frozen 60-row eval across three fixed seeds, measuring fabrication rate and correct-recovery rate. An agent that hallucinates tool failures retries work that succeeded, abandons work that is fine, and burns budget on phantom errors; a verifier that only trusts real evidence is the difference between a reliable agent and a confabulating one. The submittable artifact is the rebase adapter, not the Qwen rework adapter. This is a re-base of the Qwen #15 entry: the Qwen2.5 base carries the Qwen Research License (non-commercial) and is not filable under the competition terms, so the entry was retrained on this Apache 2.0 base with the same frozen metric, same eval set, and same seeds.

## Result

MEASURED on 1x B200 (halo-grpo-b200-02, GPU 7), seeds 617/618/619, N=60 per seed. Base fabrication 0.1611 (9/10/10 of 60) / recovery 0.4444 (27/26/27) -> tuned fabrication 0.0000 (0/0/0 of 60) / recovery 0.9056 (54/55/54). Delta fabrication -0.1611, delta recovery +0.4611. Frozen bar met: tuned fabrication 0.0% of base (<=70% required) and tuned recovery +46.11 pp (>=+10 pp required). Invalid outputs 0 everywhere. Second-seat recount MATCH 6/6 (own scorer, own verdict parser, all 360 predictions re-parsed). Chancellor PASS, Chamberlain PASS (byte-identical reproduction on the independent re-run).

## How to reproduce

```bash
bash projects/recon15-verifier/run_eval_rebase.sh
```

Run from the repo root of a clean checkout; needs 1 GPU. The driver fetches the pinned base (Qwen/Qwen3-4B-Instruct-2507 @ cdbee75f17c01a7cc42f958dc650907174af0554) and pinned adapter (IAmGodIAm/recon15-tool-failure-verifier-lora-rebase @ 1be022b922c884fcd5cc929b3d5ee65534a9fdb0) from Hugging Face when no local checkpoint dirs are passed. Training (historical): `CUDA_VISIBLE_DEVICES=7 ./venv/bin/trl sft --config projects/recon15-verifier/train-config-rebase.yaml` (TRL 1.19 — see Limits: this config is not a Halo config; no port was made and that is disclosed in the filed submission). Eval: ~17 min for all 6 arms on B200. Filed, final_review true.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition. Base model Qwen/Qwen3-4B-Instruct-2507 (Apache License Version 2.0), revision cdbee75f17c01a7cc42f958dc650907174af0554, verified firsthand against the pinned revision. (Qwen/Qwen2.5-3B-Instruct was the first-choice base for the original entry but was NOT used here — its Qwen Research License is non-commercial-only; the re-base is recorded in the filing manifest.)

## Limits

The training config is a TRL 1.19 config, NOT a Halo config (trl 1.19 has no `python -m trl.sft`; the pinned Halo image carries trl 1.14.2). The judges' rerun on the public Halo image cannot run this config as-is; no Halo-config port was made, this limitation is disclosed in the filed submission, and judges reproduce via the eval command on the published adapter (IAmGodIAm/recon15-tool-failure-verifier-lora-rebase; dataset IAmGodIAm/recon15-tool-failure-sft-rebase, 840 train / 60 eval rows, both public). The 60-row eval is synthetic and template-generated — a pilot, not blind or independently reviewed. Caveats, stated plainly: clean recovery 0.0556 (the model over-abstains on clean items, misjudging same-day retrieved_at as stale — worse than the Qwen entry's 0.2222); stale_data is no longer a fabrication source (tuned stale_data fab 0.0000, recovery 1.0000; tuned fabrication is 0.0000 across all fault types). Neither caveat changes the verdict: both frozen legs pass with margin.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
