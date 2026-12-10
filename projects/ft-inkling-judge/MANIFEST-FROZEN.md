# MANIFEST-FROZEN — ft-inkling: Chancellor-judge transfer to Inkling-2-Mini

- Track: ft-inkling (NEW track). Branch: ft-inkling. Base commit: `b33183caa566f75af85d7d9d71b53f28ac91bd47`.
- Run: deterministic rebuild of the Dec 9 PASS run, 2026-12-10, box `halo-expansion-inkling-02`
  (Lambda H100 80 GB PCIe, us-west-3). Halo 1.3.0 image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Status: DRAFT — Chancellor PASS + Chamberlain PASS, HF adapter PUBLISHED (public, verified by
  unauthenticated read-back 2026-12-10), box terminated. NOT filed: `final_review: false`,
  `finetune.post: ""` (X post not posted).

## Frozen inputs (all hashes verified firsthand on the box)

| File | Rows | SHA256 |
|---|---|---|
| Dataset `IAmGodIAm/chancellor-judge-sft` @ `cb834192cef40c93323c8912ae7831041c61b1ee` — train.jsonl | 600 | `83667356ceba39e9d47517cef18cd56ca0239889f284103f776df6afb79db13c` |
| dev.jsonl | 40 | `283647128118100bc8b76125d5ea0e639e79e1cab77bdd421b1e45058d8fc7bc` |
| eval.jsonl (bench) | 15 | `f6df6fc8e0ff0dec2cff2d7f73e955b71969cbd9429bf42f18976aa43fe10d10` |
| holdout.jsonl | 40 | `06ae4ca25b4ff1d4a43aa00ca77488b8b93ddd72f98af99e9a57cc7a0522ba18` |
| train-effort-none.jsonl (firing file: train.jsonl + `"reasoning_effort": "none"` per row) | 600 | `a27ab3618dc3500538b54e716bbe2dcdb4f9d20639b72f61a877be651e73833a` |

- Base: `thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, Apache 2.0.
  Weight shard `model-00001-of-00001.safetensors` 19,526,019,168 B; `mtp.safetensors` excluded.
- Recipe: `inkling2-mini-sft.yaml` (LoRA r16 / alpha 32, attention-only, 1 epoch, eff. batch 16,
  lr 1e-4 cosine, warmup 3, seed 617, max_length 1024, packing false, reasoning_effort_field
  `reasoning_effort`, `use_liger_kernel: false`, `moe_balancing: none`, pad `<|endoftext|>`).
  The box copy (`inkling2-mini-sft-box.yaml`) is identical except `model_name_or_path: /staged/base`
  (the verified pinned-revision download).
- Eval: `infer_inkling.py` (pinned Judge system prompt, reasoning effort `"none"`, decoding
  max_new_tokens 256 / do_sample / temperature 0.2 / top_p 0.95), scored by frozen `bench.py`
  (exact verdict-and-reason match; decision in the 5-verdict set). Base and tuned as SEPARATE
  processes. Seeds 617/618/619. Eval wall ~2 h 23 min for 12 invocations.
- SFT: 36/36 steps, 1 epoch, seed 617, train_runtime 442 s, train_loss 0.2551, peak GPU 53,954 MiB.

## Adapter (published)

- `IAmGodIAm/inkling-2-mini-chancellor-judge` (PUBLIC), head `c3425e30a689bbaf20e84e2d15e9490a46172a83`
- `adapter_model.safetensors` 15,471,984 B, SHA256
  `b182414031c07716a3f265bda9d445f5dbb872f5b7df4ae3f1ce8c5fe387c8f4` (checkpoint-36)
- Published `adapter_config.json` SHA256 `9a262d70ae18d5cc0163da841d77fbf2ed1043b75499378f0c812573f7cb8f77`
  (1,250 B); published `README.md` SHA256 `ce736d0a97f1f41634aec6d5a5481d5d20300e1141904bbc660347d1626053a2`
  (3,174 B). Both verified by unauthenticated re-download 2026-12-10.
- The published config changes only two fields from the box config (box config SHA256
  `d9e0e9c980acf88aeaa02b0ed743c1e5ddf824650f997a753bf293401b7e8604`, 1,193 B):
  `base_model_name_or_path` `/staged/base` → `thinkingmachines/Inkling-2-Mini`, and
  `revision` null → `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
- NOTE (recorded, not explained away): the adapter config shows `lora_dropout: 0.05`;
  Dec 9's showed 0.0. The yaml sets no dropout in either run.
- NOTE: this run's adapter SHA differs from Dec 9's (`d0a621552ca0dbf6ad9f0a5385fc781b3288be30c9a8e6c518ff621cf0d8d8cf`).
  A SHA mismatch vs Dec 9 is a NOTE, not a failure — the scores are the bar, and this run
  beats Dec 9 (13.00/15 vs 12.33/15; 38.33/40 vs 36.67/40).

## Measured numbers (frozen eval; N per seed: bench 15/seed x 3, holdout 40/seed x 3)

| arm | seed | bench /15 | holdout /40 |
|---|---|---|---|
| base | 617 | 4 | 4 |
| base | 618 | 3 | 5 |
| base | 619 | 3 | 8 |
| tuned | 617 | 13 | 38 |
| tuned | 618 | 13 | 38 |
| tuned | 619 | 13 | 39 |

| arm | bench mean /15 | bench % | holdout mean /40 | holdout % |
|---|---|---|---|---|
| base | 3.33 | 22.2% | 5.67 | 14.2% |
| tuned | 13.00 | 86.7% | 38.33 | 95.8% |

- Deltas: bench +9.67/15 (+64.4 pp), holdout +32.67/40 (+81.7 pp).
- False accepts 0 in all 12 cells; tuned invalid 0 in all 6 tuned cells.
- Frozen bar PASS: tuned beats base on both sets, every seed.

### 95% intervals (per-seed Wilson, z=1.96 — the per-seed interval governs; pooled-across-seeds counts are repeats, not independent evidence)

- Tuned bench 13/15 → [62.12%, 96.26%] (all three seeds).
- Tuned holdout 38/40 → [83.50%, 98.62%] (seeds 617/618); 39/40 → [87.12%, 99.56%] (seed 619).
- Base bench 4/15 → [10.90%, 51.95%] (seed 617); 3/15 → [7.05%, 45.19%] (seeds 618/619).
- Base holdout 4/40 → [3.96%, 23.05%] (seed 617); 5/40 → [5.46%, 26.11%] (seed 618); 8/40 → [10.50%, 34.76%] (seed 619).
- Headline deltas, Newcombe 95% intervals, EXPLICITLY LABELED pooled-across-seeds:
  bench +64.4 pp [45.41, 76.43] pp; holdout +81.7 pp [72.65, 87.32] pp.

## Verification chain (COMPLETE)

- Coordinator PASS (run findings `hidden_files/halo-expansion-inkling-retrain-2026-12-10.md`).
- Chancellor PASS — fresh recount from the raw generations with an independent script:
  12/12 MATCH, headline arithmetic CORRECT, interval check done, frozen bar PASS
  (`hidden_files/halo-expansion-inkling-chancellor-2026-12-10.md`).
- Chamberlain PASS — independent GPU re-run, own harness, tuned only: 0.00 pp deviation
  on both sets; prediction + raw files byte-identical to the run lane's; headline-delta HOLDS
  (`hidden_files/halo-expansion-inkling-chamberlain-2026-12-10.md`).
- Overlap check (Chamberlain, eval vs the 600-row train set): 0 exact, 0 near-duplicate
  (Jaccard ≥ 0.90); highest best-Jaccard 0.239 bench (`book-01`) / 0.220 holdout (`hold-29`).
- Disclosure: the eval sets are templated synthetic Judge cases from the same generator
  family as the train set.
- Tuned misses (identical across seeds): bench `aud-04`, `press-04` (gold WAIT_APPROVAL /
  approval_missing, predicted REWORK / state_mismatch); holdout `hold-12` (gold REWORK /
  state_mismatch, predicted HALT_INSTRUMENT / check_unavailable) and `hold-24` (gold
  WAIT_APPROVAL / approval_missing, predicted REWORK / state_mismatch) on seeds 617/618;
  seed 619 misses `hold-12` only.
- Chancellor extraction note: base-618-holdout row `hold-03` contains a complete, well-formed
  verdict in the answer channel whose generation ended after the closing `}` before the
  `<|end_message|>` tag was emitted (256-token cap); it parses and matches gold exactly, so
  it counts. It is the ONLY unclosed-but-complete JSON in the packet; every other unclosed
  payload is genuinely truncated mid-JSON.

## Burn

- Box launched ~06:10 EST (11:10 UTC) 2026-12-10; terminated after publish (see publish
  findings). Final burn in `hidden_files/halo-expansion-inkling-publish-2026-12-10.md`.
  Lane hard cap $25 at $3.79/hr.
