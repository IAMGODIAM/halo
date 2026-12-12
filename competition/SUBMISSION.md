# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks):
- Reference row (optimization tracks):
- Best-use tracks: none
- Team lead: @IAmGodIAm
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

Round 3 of EDEN Stage 5 post-trains Nemotron 3.5 Lightning with a LoRA offline-GRPO recipe in Halo (r32/alpha64, lr 5e-06, 180 steps, DAPO) on a 1,680-group preference dataset scored by a frozen ChooseLoop grader. Round 2 had perfectly learned *what* to teach but never taught at tick 1; round 3 adds 240 no-lesson groups (teach without a lesson, in states more distinguishable from the tick-0 hinge than tick 1 is) and generalises the tick-1 expert injection to any turn ≥ 1 with zero teach completions. Training is fresh from base on 1 GPU; the tuned model is served as a merged full model because vLLM 0.32.0 cannot load this EP-expert LoRA adapter.

## Result

Mean paired objective delta on the frozen held-out teaching eval (N=20 episodes per seed, 3 seeds, --determinism): base 0.0, tuned 0.7833. Per seed — 617: base 0.0 / tuned 0.775; 618: base 0.0 / tuned 0.8125; 619: base 0.0 / tuned 0.7625. Completions of 20 per seed: base 0/0/0, tuned 17/18/17 (round 2 was 2/2/2). Determinism 120/120 identical, 0 mismatches. First-teach t3–t4 49/60, never 2/60 (round 2 never 45/60). Measured on 1x B200 per server (base GPU 0:8124, tuned GPU 7:8128; the rerun wrapper defaults to GPUs 0/1, overridable via BASE_GPU/TUNED_GPU), pinned sampling temp 0.8 / top_p 0.95, config hash b279dc86… frozen. The mean beats round 2's +0.1542 bar by 5.1×.

## How to reproduce

```bash
bash projects/eden-stage5/run_eval.sh
```

Fetches the base and the adapter from Hugging Face, merges the adapter onto the base, serves both, and runs the frozen eval on seeds 617/618/619. Needs 2 GPUs on one node, ~15 minutes excluding the network-bound base (~62 GB) + adapter (~1.7 GB) downloads. Training: `bash projects/eden-stage5/run_train.sh` (180 steps, ~11 minutes on 1x B200).

## What it builds on

- https://github.com/whitecircle/halo/tree/competition
- Base model nvidia/Nemotron-3.5-Lightning-30B-A3B-BF16, revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 (OpenMDW License 1.1 — no commercial-use or redistribution restriction)

## Limits

The tick-1 gap is unclosed: no eval episode teaches at t1 or t2; the earliest first-teach is t3. The eval is a synthetic teaching-task harness (one rubric shape, held-out skill family), not blind or independently reviewed. The base model repo is gated on Hugging Face (anonymous resolve of the pinned revision returned 401 on 2026-12-08, and a clean-image acceptance run on 2026-12-12 reproduced the same 401 at base fetch), so a token-less rerun cannot fetch the base without prior licence acceptance. vLLM 0.32.0 and stock PEFT 0.22.0 cannot load the adapter; the tuned model must be served merged. The 59G merged model is not published; only the 1.7G LoRA adapter is the submitted checkpoint.

## Acknowledgment

- Rules read and accepted by: @IAmGodIAm, 2026-12-08
