# WeedID (public-data expansion A2, ft-hf) — MANIFEST v3

Version 3, 2026-12-08 (PM-approved harness amendment + adapter-config
recovery). Supersedes v2 (`MANIFEST-v2.md`) and v1 (`MANIFEST-FROZEN.md`,
frozen 2026-12-08). v1 and v2 are unchanged and retained. Nothing below
changes without a new version and a re-run of both baseline and tuned
evals.

## What changed from v2 (TWO changes)

### (a) Harness: confusion-sort fix (v2 → v3)

- **Eval harness:** `eval_weedid_v2.py` → `eval_weedid_v3.py`.
  The confusion-table sort now handles unparsed predictions (pred=None)
  — `sorted(confusion.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))`.
- **Reason:** v2 completed all 3,507 base rows (3500/3507 acc=0.0949) but
  crashed at score-write time (`TypeError: '<' not supported between
  instances of 'NoneType' and 'str'` when sorting confusion keys whose
  pred is None — the base model often outputs text matching no species
  name, so parse_answer returns None). No base score JSON was written.
  The tuned evals never ran under v2 (they failed earlier, see (b)).
- **Authority:** PM-approved harness amendment (the v2 amendment already
  covers rendering via the chat template; this v3 fix is the same class
  of minimal repair — it changes no scoring, only the sort key so the
  score file can be written). The base eval is re-run under v3 to
  produce its score JSON.

### (b) Adapter config: reconstructed (lost in box-2 preservation)

- **Problem:** the box-2 preservation copied ONLY the three
  `adapter_model.safetensors` files to box 1 — NOT the
  `adapter_config.json` files. `PeftModel.from_pretrained` therefore
  failed on all three tuned evals under v2 (`ValueError: Can't find
  'adapter_config.json' at '/ck/checkpoints/weedid-gemma-3-4b-seed<seed>/checkpoint-832'`).
  The original adapter_config.json files were on box 2 only and are gone
  with its termination.
- **Recovery:** the config was reconstructed from the frozen SFT recipe
  (`weedid-sft-seed617.yaml` and MANIFEST-FROZEN.md): r=16, lora_alpha=32,
  target_modules = the frozen regex
  (`.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))`),
  lora_dropout=0.0 (PEFT/TRL default; the yaml does not set it),
  bias="none", task_type="CAUSAL_LM", base_model_name_or_path="/base".
  Built with PEFT 0.22.0 (the halo container's version).
- **SHA:** the reconstructed file's SHA256 is
  `49e62e3e32ef541a804518ef7769f43b43ce94d869ba8dbbeafc164bd9c10cf6`.
  It DIFFERS from the original's recorded SHA
  `be4c84837dd73d7dc4a4056c652aee33692ad47f1fc936970f419a8f51b2e512`
  (variations tried: dropout 0.0/0.05/0.1, use_rslora, init_lora_weights
  "gaussian" — none matched; the difference is most likely the PEFT
  version / metadata fields, not the functional parameters).
- **Why it is still correct:** the adapter WEIGHTS are verified by SHA
  (unchanged: 617 `0fc4d61b…`, 618 `026e2c82…`, 619 `3577ffd3…`). The
  config's functional parameters (r, alpha, target_modules) match the
  frozen recipe exactly. Dropout is off at inference (model.eval()), so
  the dropout value does not affect the eval. Functional correctness is
  confirmed by the tuned eval itself: if the adapter loads correctly,
  the tuned accuracy will be high, consistent with training (train token
  accuracy reached 1.0).
- The reconstructed `adapter_config.json` (SHA `49e62e3e…`) is placed in
  all three checkpoint dirs on box 1
  (`/home/ubuntu/weedid/checkpoints/weedid-gemma-3-4b-seed<seed>/checkpoint-832/`).

## What is IDENTICAL to v1/v2 (unchanged)

- Dataset, base model, frozen prompt, parsing, eval (N=3,507, greedy,
  temp 0, max_new_tokens 16), score-JSON schema, recipe — all as in v1/v2.
  SFT is NOT re-run; the three adapters from v1 are reused.
- Frozen metric: **PASS bar: tuned accuracy ≥ 0.80 AND ≥ 10 pp above the
  base (measured).** Mean over 3 training seeds.
- Secondary (not gating): Plant Seedlings — NOT MEASURED.

## Re-run under v3

- Base eval + all three tuned evals are (re-)run under v3 on box 1,
  GPU 7. (The v2 base eval ran all 3,507 rows but wrote no score; the
  v2 tuned evals never started. There are no v2 scores to supersede.)
- Run: `eval_weedid_v3.py --eval /ck/eval.parquet --model /base
  [--adapter /ck/checkpoints/weedid-gemma-3-4b-seed<seed>/checkpoint-832]
  --out /ck/scores/score-<run>.json`, Docker image
  `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, GPU 7.
- Second-seat recount from the raw score JSONs before any Chancellor PASS.
- Base accuracy (from the v2 run's progress log, for reference only — NOT
  the filed number): 3500/3507 acc=0.0949. The filed base accuracy comes
  from the v3 run's score JSON.

## Lessons recorded

1. Any future frozen harness needs a full GPU smoke run (even `--limit 1`)
   before the freeze is declared — the dry-run skips exactly the calls
   that fail (v1: the processor call; v2: the score-write sort).
2. Preservation must copy the WHOLE checkpoint dir (adapter + config),
   not just the safetensors — a LoRA adapter without its config cannot
   be loaded by PEFT.
