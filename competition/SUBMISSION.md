# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Base (Apache License 2.0 — NOT the Qwen Research License)
- Category (optimization tracks): n/a - post-training track
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @IAMGODIAM
- Branch of the public fork that holds the final code: ft-hf-06-rebase

## What changed and why

We added a new project, projects/recon06-manifest-packaging, that post-trains Qwen3-4B-Base with a LoRA SFT recipe (qwen3-4b-base-sft-rework-box.yaml) to act as a manifest packaging automator: given a run directory as text (score JSONs, data-file shas, adapter files, training log, manifest draft), it returns the completed submission manifest with all 35 fields exact, the discrepancy list, and the verdict (PASS/FAIL). The training data is synthetic and template-generated (480 rework train rows, shared with the #06 Qwen rework), produced by projects/recon06-manifest-packaging/build_dataset.py. A paired evaluator (eval_manifest_durable_1536.py + score.py, driven by run_eval.sh) scores the base model and the adapter on a frozen 30-row eval across three fixed seeds, measuring exact-match fill and discrepancy detection across four planted classes (wrong_hash, wrong_recount, missing_N, stale_header), with a guardrail of zero false PASS verdicts on hash-mismatch rows. A submission manifest with a wrong adapter hash or a headline mean that does not recount is a filing failure, not a capability gap; an automator that recomputes every derived field, compares it against the draft, and states the verdict is the check that makes a filing trustworthy. The submittable artifact is the v2 re-base adapter (checkpoint-87) evaluated at max_new_tokens 1536. The v1 re-base adapter failed its frozen bar (tuned 0.000) because the model never stopped generating; the v2 stop-token fix (assistant turns end in `<|endoftext|>`, the token the base already knows) reverses it completely. This is the Apache-2.0 re-base of the #06 manifest-packaging task.

## Result

MEASURED on 1x B200 (halo-grpo-b200-01, GPU 3 for the v2 eval, GPU 3 for the Chamberlain re-run), seeds 617/618/619, N=30 per seed. Tuned accuracy 1.0000 (30/30 on every seed), 0 guardrail violations. Detection per seed: missing_N 10/10, stale_header 9/9, wrong_hash 14/14, wrong_recount 10/10. Verdict values per seed: PASS 6 / FAIL 24 — the 6 clean rows PASS, the 24 planted rows FAIL, exactly as gold expects. Base (from the v1 re-base findings — same base model, same frozen eval set, NOT redone for v2): accuracy 0.000, 5 guardrail violations total (1/0/4 per seed), detection 0 everywhere. Deltas: accuracy +100.00 pp vs base, +100 pp vs v1 tuned (0.000). Frozen bar met with margin: accuracy >=70% (100.00%), guardrail 0 violations. Chancellor PASS, Chamberlain PASS (independent re-run 2026-12-08 17:36–18:14 UTC; eval report byte-identical to the v2 eval lane's; preds-617/619 byte-identical; preds-618 differs only in one row's free-form discrepancy detail text, scored content identical). The submittable adapter is the v2 re-base adapter (checkpoint-87); the v2 merged model (8,044,982,080 B, SHA256 a44f18aa…) was NOT preserved — it was lost when box 1 was terminated (2026-12-08 15:52 EST). It is rebuildable from the adapter + base and is NOT the filing artifact; the adapter (SHA256 ebd3239b…, 264,309,400 B) is preserved on public Hugging Face.

## How to reproduce

```bash
bash projects/recon06-manifest-packaging/run_eval.sh
```

Needs 1 GPU on the competition image with staged base and adapter checkpoints. Training: LoRA r64/alpha128, 87/87 SFT steps, train_loss 0.02837, via the Halo SFT launcher on the rework config. Merge: `merge_adapter_rebox_v2.py` (peft merge_and_unload) in the Halo `blackwell-1.3.0` container (36 s). Eval: ~10–11 min per seed on B200; the 1536-cap eval runs ~32 min for 3 seeds.

## What it builds on

White Circle Halo, competition branch (Apache-2.0): https://github.com/whitecircle/halo/tree/competition. Base model Qwen/Qwen3-4B-Base (Apache License 2.0), revision 906bfd4b4dc7f14ee4320094d8b41684abff8539. Recipe ported from the proven ft-mistral judge recipe.

## Limits

Caveats, stated plainly (none changes the verification verdict): (1) THE EVAL IS SATURATED — 30/30 on all three seeds, in both the v2 eval and the independent Chamberlain re-run. The frozen bar is met with maximum margin, but the 30-row eval no longer discriminates beyond the bar — the number is a ceiling. A harder eval would be needed to rank this entry against other perfect scorers. (2) THE V1 RE-BASE FAILED ON STOPPING, NOT ON CONTENT — v1 tuned 0.000 because the model never stopped generating; its detection was already perfect. The v2 stop-token fix is verified (P(`<|endoftext|>`) = 1.000000, rank 1). (3) THE MERGED MODEL WAS NOT PRESERVED — the v2 merged model (8,044,982,080 B, SHA256 a44f18aa…) was lost when box 1 was terminated (2026-12-08 15:52 EST). It is rebuildable from the adapter + base; the adapter is the filing artifact and is preserved on public Hugging Face. (4) THE APACHE 2.0 LICENSE — the base model is under the Apache License 2.0. The LICENSE file was fetched from the pinned base revision (SHA 832dd9e0…); no NOTICE file exists in the base repo.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @IAMGODIAM, 2026-12-05
