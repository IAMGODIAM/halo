# Agent Failure-Mode Classifier — Halo ft-gpt-oss writeup

**Track:** ft-gpt-oss. **Team lead:** @IAMGODIAM. **Base model:** openai/gpt-oss-20b, revision 6cee5e81ee83917806bbde320786a8fb61efebee (Apache 2.0). **Status:** MEASURED, quality gate PASS, Chancellor recount ALL-MATCH, Chamberlain GPU re-run PASS (see submission notes).

## What we did and why
We post-trained gpt-oss-20b with a LoRA SFT recipe in Halo to classify agent trajectory steps into exactly one of six house failure modes: CLEAN, Shortcut Spiral, Confidence Mirage, Phantom Verification, Tunnel Vision, Deferred Debt. The base model reasons well but does not know the house taxonomy boundaries: macro-F1 0.7889. The tuned adapter reaches macro-F1 1.0000 on every seed. Why: an agent fleet that cannot name its own failure modes cannot route, halt, or repair them; a small adapter that speaks the taxonomy exactly is the cheapest instrument.

## Method
- Recipe: Halo 1.3.0 SFT, LoRA r16/alpha32 dropout 0.05, attention q/k/v/o only (MoE experts are fused MXFP4 tensors decoded to bf16, not LoRA targets), 2 epochs, effective batch 16 (2x8), lr 1e-4 cosine, warmup 2, max_length 512, packing false, seed 617, live frozen attention sinks (reset_sinks false), eager attention, router_aux_loss_coef 0.001, gpt-oss multiturn template with final-channel completion marker. 72/72 steps, train_runtime 132.2 s, train_loss 0.01444, 1x H100 80GB (Lambda, credits).
- Data: alt2 synthetic failure-mode dataset, reused proven recipe/dataset. Train 600 rows (100/class), eval 240 rows (40/class), public at IAmGodIAm/ft-gpt-oss-failure-mode-sft. Train sha256 d6d07f25aae280f45c67b3a8b0ad6292e35bee5ce7b195fac27db00b28ad5a74; eval sha256 4f8a5844d575eb72a012ff43a9cafb9dc855b9ebdf0bd8eb9b93293e2b4c6f8b.
- Eval: paired base vs adapter, same harmony prompt (reasoning low), temp 0.2, top_p 0.95, max_new_tokens 256, seeds 617/618/619, N=240 per seed. Final-channel parse; unparseable counts wrong.
- Frozen quality gate (filed before any run): tuned macro-F1 >= 0.85 AND >= base + 10pp AND parse-fail <= 5%. PASS on all legs.
- Adapter: checkpoint-72, adapter_model.safetensors 16 MB, sha256 79edcc0a5f34b5cfd69cde8439855153a8330913b3ae3c38ec6b8d4be0d6265d, public at IAmGodIAm/ft-gpt-oss-failure-mode-lora.

## Results
MEASURED, N=240 per seed, seeds 617/618/619:
| run | accuracy | macro-F1 | parse-fail |
|---|---|---|---|
| base 617 | 0.7917 | 0.7951 | 0 |
| base 618 | 0.8000 | 0.8045 | 0 |
| base 619 | 0.7667 | 0.7671 | 0 |
| base mean | 0.7861 | 0.7889 | 0 |
| tuned 617/618/619 | 1.0000 each | 1.0000 each | 0 |
Delta macro-F1 +21.11pp. Per-class tuned F1 1.0000 all six classes, all seeds.

## Caveats, stated plainly
Eval is synthetic and templated, same generator family as train; a perfect score measures taxonomy/template fit, not generalization to real trajectories. A real-trajectory holdout is required before any generalization claim. One training seed (617); eval repeated 3 seeds.

## How to reproduce
bash projects/ft-gpt-oss/run_eval.sh (clean Halo image, 1x H100, public base + adapter, no tokens). Training: halo launch sft projects/ft-gpt-oss/gptoss20b-sft.yaml with dataset paths adjusted to the lane mount.

## Platforms used
Lambda Cloud 1x H100 SXM 80GB (credits) for training and eval. Hugging Face for adapter, dataset, and this writeup Space. No partner_tracks claimed.
