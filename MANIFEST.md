# EDEN Stage 5 round 3 — filing manifest (ft-nemotron)

- **Entry:** EDEN Stage 5 round 3 — offline-GRPO LoRA post-training of Nemotron 3.5 Lightning
- **Track:** ft-nemotron
- **Branch:** ft-nemotron (created from `competition`, base commit b33183caa566f75af85d7d9d71b53f28ac91bd47)
- **Filing status (2026-12-08):** DRAFT, final_review false. Chancellor PASS + Chamberlain PASS (byte-identical independent re-run). HF adapter + dataset PUBLIC (verified by public read-back — see § HF publication). Writeup URL owed. X post owed. **Push NOT DONE — branch ft-nemotron does not exist; branch-creation approval expired unanswered 2026-12-08 ~10:12 EST (approval_id connector-attempt-5768488bc72224324bcba1fd4aa7f8f43abbbd03ba839bbca0e3a1de4b083176), NOT retried per the approval instruction. A fresh approval is needed to create the branch and push.**
- **Authority:** Chairman's word 2026-12-08 09:25 EST ("Send approved again. Submit the 6 that qualify."); parent brief halo-submit-six-BRIEF.md.

## Verified numbers (all firsthand)

| item | value |
|---|---|
| Mean paired delta (tuned − base) | +0.7833 vs round-2 bar +0.1542 (5.1×) |
| Per-seed deltas | +0.7750 / +0.8125 / +0.7625 (seeds 617/618/619) |
| Base means / tuned means | 0.0 all seeds / 0.775 / 0.8125 / 0.7625 |
| Wins | 3/3 |
| Determinism | 120/120 identical, 0 mismatches |
| Completions per seed | 17/18/17 (round 2: 2/2/2) |
| First-teach | t3–t4 49/60, never 2/60 (round 2: never 45/60) |
| Config hash (frozen) | b279dc86efd0b54bafe0d72ff01f17704010749ae3c48a65f1394f7e15d10864 |
| Dataset | 1,680 groups, SHA256 ea75742229506bc8f691be73264ebdcbeccfb1221c3f280396a87a3c8d6cee02, 7,917,695 B |
| Adapter | SHA256 408d07522f7907828649be2f089f36e91983156cb6e0ac39e9513c04ef8343dc, 1,748,937,984 B, 232 tensors / 116 LoRA pairs |
| Merged shards | 792b963c432de361b738d2bcd77cf45e90598436e8cfb9b80368b3bf78f37a0a / ff614f15e126665fd9c0c2f6693dce37db295e08d17cf2a6ca94fa6d688b1188 (59G, NOT uploaded) |
| Recipe SHA256 | fd76e3204ce56a401f14e66c7e68906ac534a13e8487a3e076e3abb0a9060b23 |
| Training | 180/180 steps, 637.4 s, final train_loss −0.06343, GPU 7, peak 69,562 MiB |
| Base model | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 @ a9904d24bcc1d289a1950fa9d2b978c47cf903b9 |
| Base licence | OpenMDW-1.1 — licence gate PASSED firsthand (see WRITEUP.md § Licence) |
| Base LICENSE SHA256 | d7c8a9e5d1896d0a9588319cc7b1433e64645ad6d9e55632c30b78d8c038c23b |

## Honest limit (stated plainly)

The tick-1 gap is unclosed — no eval episode teaches at t1 or t2; the earliest first-teach is t3.

## Files in this staging dir

- `MANIFEST.md` (this file), `WRITEUP.md`
- `competition/submission.yaml` (valid YAML, track ft-nemotron, final_review false), `competition/SUBMISSION.md`, `competition/MANIFEST.md`, `competition/WRITEUP.md`
- `projects/eden-stage5/` — entry code and data:
  - `full-offline-grpo-lightning-ep1-lora-round3.yaml` (as-run recipe, SHA fd76e320…)
  - `run_train.sh`, `run_eval.sh` (runnable wrappers)
  - `merge_manual_r3.py` (as-run merge, SHA dbad0245…)
  - `scripts/` — paired_eval.py, core_driver.py, eval_one.py, replay.py, verify_receipt.py, devils_advocate.py, memorization_probe.py (from box /home/ubuntu/stage5-eval/scripts/)
  - `eden_rl/` — the eval harness package (from box)
  - `configs/` — task-teaching-heldout-v1.yaml, splits-v1.yaml (from box)
  - `data-gen/` — gen_completions.py, score_completions.py, score_completions_nl.py, inject_teach.py, build_cf.py, sim_nl.py, sim_continuation.py; prompts-all.jsonl filed as prompts-all-part00..06.jsonl (240 lines each; concatenated SHA ffdbf08c…; part SHAs f5db2f7d…, cf077770…, ebf78cf6…, 46480dbc…, 6da8a197…, 4f5203d7…, 9d88ec83… — part06 is byte-identical to prompts-nl.jsonl), prompts-nl.jsonl (SHA 9d88ec83…); task-teaching-v2/light-v1/rest-v1.yaml; score-base/score-report.json, score-nl/score-report.json, inject-report.json, sim-nl.json
  - `results/` — summary-r3-seed617/618/619.json (measured summaries)

## HF publication (DONE — public, verified by public read-back 2026-12-08)

- Adapter repo: `IAmGodIAm/eden-stage5-nemotron-lightning-lora-r3` — PUBLIC (private: false). Files: adapter_model.safetensors (LFS oid 408d07522f7907828649be2f089f36e91983156cb6e0ac39e9513c04ef8343dc MATCHES, 1,748,937,984 B), adapter_config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja, README.md (public read-back bytes SHA 974457c84efd5c9ae9887fee8b694f5cb553e726ed9d0d03916aca6de024c3d8 — matches the filed copy), LICENSE (OpenMDW-1.1, SHA d7c8a9e5…). Upload commit b2a79605accb4ef8b1ec32a40a785fb9813aaef8 (safetensors; one transient S3 part-68 retry, recovered). Streamed box → RAM → Hub via hidden_files/hf-cached-upload.py; small files via hf-text-upload.py. No weights written to local disk (one accidental 1.7 GB curl download to /tmp was killed mid-flight and deleted — no weight bytes remain locally).
- Dataset repo: `IAmGodIAm/eden-stage5-teaching-sft-r3` — PUBLIC (private: false). Files: dataset-round3.jsonl (public read-back SHA ea75742229506bc8f691be73264ebdcbeccfb1221c3f280396a87a3c8d6cee02 MATCHES, 7,917,695 B), README.md (byte-identical read-back). Upload commit be4f15bf0514a8bdb38017883ab464cdbcc58cfd (data), 0d57e116b0e366c5428b9e209f7092dafe8689fd (README).

## Remaining gates (in order)

1. ~~HF adapter + dataset public, verified by public read-back (LFS oid / SHA match).~~ DONE 2026-12-08.
2. Push branch ft-nemotron (branch does NOT exist — needs a FRESH approval to create from competition @ b33183ca… and push; previous branch-creation approval expired unanswered, ID connector-attempt-5768488bc72224324bcba1fd4aa7f8f43abbbd03ba839bbca0e3a1de4b083176) + read-back verification + sync record. Push command (from the rebase-lane pattern): `/opt/hatch/bin/github push-files --owner IAMGODIAM --repo halo --branch ft-nemotron --message "Halo submission filing (draft, final_review false): ft-nemotron - eden-stage5-round3 (Nemotron 3.5 Lightning)" --source-dir <staging-dir> --paths-file /tmp/halo-submit-six/stage5-round3/paths.txt` (51 paths, 6,630,148 B, hf-adapter/ + hf-dataset/ excluded — they are HF inputs, not branch files). Branch creation first: `create_branch` owner IAMGODIAM, repo halo, branch ft-nemotron, from_branch competition.
3. Writeup published (public URL) → fill submission.yaml `writeup`.
4. X post (real, links writeup URL) → fill `finetune.post`.
5. Flip final_review — PM step only; this lane does NOT flip.
