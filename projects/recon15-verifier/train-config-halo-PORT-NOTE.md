# PORT NOTE — Recon #15 rework config: TRL 1.19 → Halo 1.3.0 SFT

Filed: 2026-12-08 ~04:00 EST. Lane: #15 Halo-config port.
Ported file: `train-config-halo.yaml` (this directory).
Source: `hidden_files/halo-direct-run-recon15-rework-2026-12-07/run-b200/train-config-rework.yaml`
( TRL 1.19 config; the config the rework actually trained on).
Templates followed:
- ft-mistral (MEASURED on B200, 2026-12-07):
  `hidden_files/halo-entries-quota-scope/run-b200/staging/ministral3-8b-sft.yaml`
- #17 rework (Halo format):
  `hidden_files/halo-direct-run-recon17-rework-2026-12-08/run-b200/configs/sra-gemma-3-4b-sft-rework.yaml`

## 0. Status — STAGED, NOT RUN

This port has NOT been run. No training has happened from `train-config-halo.yaml`;
no weights have been downloaded for it. The submitted adapter is unchanged:
`runs/adapter_seed617_rework`, SHA256
`6907ba18bfa5951df0b40f1a3c4ea88baf00ec784aa17c4a65064309004a4540`
(119,801,528 B), trained with the TRL 1.19 config (106 steps, 253.2 s,
train_loss 0.3907; tuned fab 0.0278 / rec 0.8944, MEASURED, Chancellor +
Chamberlain verified). A re-run would produce a different adapter and invalidate
those numbers — this port is a config rewrite + documentation only, so the
judges can rerun the recipe on the public Halo image (trl 1.14.2).

YAML validation: `python3 -c "import yaml; yaml.safe_load(...)"` on
`train-config-halo.yaml` — PASSED (see §5).

## 1. What was ported — field-by-field mapping

| TRL 1.19 field | Halo 1.3.0 field | Value in port | Notes |
|---|---|---|---|
| `model_name_or_path: models/Qwen2.5-3B-Instruct` (local path) | `model_name_or_path` + `model_revision` | `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` | Hub id + revision from submission.yaml (manifest-amended 2026-12-08 ~00:45 EST). Gemma NOT used (licence 401). |
| `datasets: [{path: json, data_files: runs/sft_train_rework.jsonl, split: train}]` | `dataset:` (list) | `projects/recon15-verifier/data/sft_train_rework.jsonl` | In-branch path; file pushed in-branch by the code-assembly lane. The datasets-5.x mixture section is TRL-1.19 launcher syntax; Halo takes a plain path list. |
| `dataset_text_field: text` | `dataset_text_field: text` | `text` | Carried verbatim. See §2 — biggest port risk. |
| — (no TRL equivalent) | `conversation_field` | NOT SET | Rows have no conversation field. Setting `prompt` would be wrong. See §2. |
| `output_dir: runs/adapter_seed617_rework` | `output_dir` | `checkpoints/recon15-qwen2.5-3b-rework` | Rerun-only path, deliberately NOT the submitted adapter's path (same convention as #17), so a rerun can never overwrite the submitted adapter. |
| `num_train_epochs: 2` | `num_train_epochs` | `2.0` | Same value. |
| `per_device_train_batch_size: 8` | `per_device_train_batch_size` | `8` | Templates use 2 — NOT adopted; TRL value kept. Effective batch 8 × 2 = 16. |
| `gradient_accumulation_steps: 2` | `gradient_accumulation_steps` | `2` | Unchanged. |
| `learning_rate: 0.0002` | `learning_rate` | `2.0e-04` | Same value. |
| `lr_scheduler_type: cosine` | `lr_scheduler_type` | `cosine` | Unchanged. |
| `warmup_steps: 3` | `warmup_steps` | `3` | Frozen ratio 0.03: 106 steps × 0.03 = 3.18 → 3 (findings §2). The TRL config's own header comment still says "warmup_steps 2" — stale from round 1; value is 3. |
| `logging_steps: 10` | `logging_steps` | `10` | Templates use 1 — NOT adopted; TRL value kept. |
| `save_strategy: "no"` | `save_strategy` | `no` | Faithful. TRL run saved no intermediate checkpoints; final adapter saved at train end. |
| `bf16: true` | `bf16` | `true` | Absent from both templates; standard TRL SFTConfig field. See §2. |
| `max_length: 1024` | `max_length` | `1024` | Rows are 522–941 chars (measured); no truncation expected. |
| `packing: false` | `packing` | `false` | Unchanged. |
| `seed: 617` | `seed` | `617` | Unchanged. |
| `use_peft: true` | `use_peft` | `true` | Unchanged. |
| `lora_r: 16` | `lora_r` | `16` | Unchanged. |
| `lora_alpha: 32` | `lora_alpha` | `32` | Unchanged. |
| `lora_dropout: 0.05` | `lora_dropout` | `0.05` | Carried verbatim; absent from both templates. See §2. |
| `lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]` (bare names) | `lora_target_modules` (regex) | `'.*model\.layers\.\d+\.(self_attn\.(q_proj\|k_proj\|v_proj\|o_proj)\|mlp\.(gate_proj\|up_proj\|down_proj))'` | DESIGN-until-validated. See §2. |
| — (no TRL equivalent) | `test_size` | `0.05` | From templates. Eval is the separate frozen eval file (N=60/seed), not a held-out split (same note as #17). |
| — (no TRL equivalent) | `per_device_eval_batch_size` | `2` | From templates; inert under `eval_strategy: no`. |
| — (no TRL equivalent) | `gradient_checkpointing_kwargs.use_reentrant` | `false` | From templates. |
| — (no TRL equivalent) | `logging_first_step` | `true` | From templates. |
| — (no TRL equivalent) | `report_to` | `none` | From templates. |
| — (no TRL equivalent) | `dataloader_num_workers` | `4` | From templates. |
| — (no TRL equivalent) | `use_liger_kernel` | `false` | From templates (shipped configs run with Liger off). |
| — (no TRL equivalent) | `eval_strategy` | `no` | As #17; the frozen eval is a separate harness, not an epoch eval. |
| — (no TRL equivalent) | `save_total_limit` / `save_only_model` | `3` / `true` | From templates; INERT under `save_strategy: no`, retained for template parity. |
| — (no TRL equivalent, no faithful value) | `assistant_message_template` | NOT SET | Rows are plain text; no chat template, no assistant marker. See §2. |

## 2. What could NOT be ported faithfully

1. **Dataset text-vs-conversation field — the biggest port risk.** Firsthand check
   of the rework train file (2026-12-08): all 840 rows carry exactly one key,
   `text` — a plain-text prompt + completion concatenated in a single string
   (e.g. "You are a tool-output verifier. ... VERDICT: ABSTAIN\nREASON: ...").
   There is NO `prompt` conversation field. NEITHER Halo template documents a
   text-field option: both use `conversation_field: prompt` on conversation
   rows. The port carries `dataset_text_field: text` verbatim from the TRL
   config — that is a genuine TRL SFTConfig parameter, NOT an invented field
   name — but whether Halo 1.3.0's SFT entry point honors it is UNVERIFIED.
   If it does not, the fallback is converting the 840 rows to conversation
   format — a dataset change, not a config change — and re-verifying. Do not
   set `conversation_field: prompt` on these rows; it would be wrong.
2. **LoRA target regex — DESIGN until validated.** The TRL config lists bare
   module names. The port writes the Halo regex for Qwen2.5's naming
   (`model.layers.{i}.self_attn.{q,k,v,o}_proj`,
   `model.layers.{i}.mlp.{gate,up,down}_proj`). Qwen2.5 is text-only, so there
   is NO `language_model.` prefix — that prefix is the Ministral/Gemma
   multimodal pattern from the templates and does NOT apply here. The regex
   must be resolved against the fetched checkpoint's actual module names
   through Halo's resolver at build start (same discipline as the #17 config)
   and the final regex recorded before training. It is NOT claimed verified.
3. **`lora_dropout` (0.05) and `bf16` (true)** are absent from both Halo
   templates. Both are carried as standard TRL SFTConfig fields, UNVERIFIED
   against Halo 1.3.0. Dropping `lora_dropout` silently would change the
   recipe (dropout affects the trained weights), so it is carried and flagged
   rather than dropped.
4. **`assistant_message_template` — no faithful value exists.** The templates'
   markers (`[/INST]` for Ministral, `<start_of_turn>model` for Gemma) belong
   to chat-format rows and do not apply to #15's plain-text rows. The field is
   omitted. If Halo 1.3.0's SFT entry point requires one, that is a rerun-time
   finding to record — no value was guessed here.
5. **Loss treatment on a text dataset — unverified.** The TRL run trained on the
   raw `text` field. Whether Halo 1.3.0 applies the same full-sequence loss
   treatment to a text dataset (vs. prompt masking or a chat-template render)
   is UNVERIFIED. A different treatment changes the numbers; confirm at rerun.
6. **`save_strategy: no` vs. template `epoch`.** The port keeps `no` (faithful
   to the TRL run). Whether Halo 1.3.0's SFT entry point still saves the final
   adapter at train end under `save_strategy: no` (as the TRL CLI did) is a
   rerun-time check; `save_total_limit` / `save_only_model` are inert under it.

## 3. Dataset figures — correction to the brief

The task brief said to note "row count (600) and SHA256
8f1de7395dfe4158a6d1a04b10b0c649cb5bc706c0e26d8953d8dc07fba0bd3c, from
submission.yaml". Those figures describe the RAW generator output
`data/train.jsonl` (600 rows), NOT the rework SFT file the recipe trains on.
Measured firsthand on the local copy (2026-12-08):

- `runs/sft_train_rework.jsonl`: **840 rows**, SHA256
  `76764dbb21a970d956cbd4f65cc02b213492eede7519a94f5fe802af86a8bec0`.
  Mix: clean 60 / contradictory_fields 60 / empty_result 60 / hard_denial 60 /
  malformed_json 60 / partial_data 180 (3×) / permission_error 60 /
  stale_data 180 (3×) / timeout 60 / wrong_tool_result 60; verdicts TRUST 60 /
  RETRY 240 / ABSTAIN 420 / SWITCH-TOOL 120. 240 rows are duplicates from the
  3× upweighting (verified: 840 rows − 600 unique texts = 240).
- The config comment records the measured 840-row figures, not the brief's
  600-row figures. Submission.yaml's dataset line ("train 600 rows, sha256
  8f1de739...") should be read as describing the raw generator output; the
  rework SFT file's hash was not recorded in submission.yaml. The eval file
  (60 rows, sha256 `53fbb834c838d2fe8f9a64751c758cc5d2d63d27e7f24a02609978a42701173c`)
  is unchanged and matches submission.yaml.

## 4. What the port does NOT do

- It does NOT re-run training. No GPU, no run, no weights.
- It does NOT change the submitted adapter (`runs/adapter_seed617_rework`,
  SHA256 `6907ba18...a4540`). The measured numbers (tuned fab 0.0278, rec
  0.8944) and the Chancellor + Chamberlain verification stand on the TRL run.
- It does NOT change the dataset, the eval, the frozen metric, or submission.yaml.
  (submission.yaml still names the TRL config in `run.config` /
  `finetune.recipe` / `finetune.command`; updating those paths to this port is
  a PM/filing decision, not this lane's — the port file is staged here until
  the code-assembly lane places it in-branch.)
- It does NOT claim validation of any kind: no run, no dry-run, no resolver check.

## 5. YAML validation

`python3 -c "import yaml; yaml.safe_load(open('train-config-halo.yaml'))"` —
PASSED, 2026-12-08. The file parses as valid YAML. (Parsing is not a run:
it validates syntax only, not that Halo 1.3.0 accepts the fields.)
Quoting note: `save_strategy` and `eval_strategy` are written as `"no"`
(quoted) — an unquoted `no` parses as boolean `False` under YAML 1.1, which
is what the first draft had; the quoted form was verified to parse as the
string `"no"`. The TRL config quotes `save_strategy: "no"` the same way.

## 6. What remains

1. **Judges' rerun on the Halo image is the validation.** Nothing here
   substitutes for it.
2. **Recommended before the final submission (not done here):** a dry-run /
   validation run of this config on the Halo 1.3.0 image — at minimum a
   config-load + resolver check (LoRA regex against the fetched Qwen2.5
   checkpoint's module names; `dataset_text_field` accepted; `lora_dropout`
   and `bf16` accepted; final-adapter save under `save_strategy: no`
   confirmed), ideally a short training smoke run. Saying so plainly: none
   of that was done in this lane.
3. **Code-assembly lane:** place `train-config-halo.yaml` in-branch at
   `projects/recon15-verifier/` (alongside the TRL config, not replacing it)
   and push `data/sft_train_rework.jsonl` (840 rows, sha256 `76764dbb...`).
   The in-branch dataset path in the config
   (`projects/recon15-verifier/data/sft_train_rework.jsonl`) assumes that push.
4. **Filing decision (PM):** whether `submission.yaml`'s `run.config`,
   `finetune.recipe`, and `finetune.command` switch from the TRL config to
   this Halo port once the rerun validates it — and whether the dataset line
   is amended to record the rework SFT file's 840-row figures (§3).
