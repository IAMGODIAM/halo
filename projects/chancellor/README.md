# Chancellor Protocol Judge

Private draft for Halo `ft-meta`: post-train an independent review model to turn contradictory workflow evidence into a structured recommendation. It cannot approve, sign, publish, spend, or execute a workflow. An approval gate and a state verifier remain outside the model. A trained model is only worth shipping if it beats the prompted base on unfamiliar phrasing without increasing false acceptance.

## Protocol

The project is an original implementation of a narrow review task inspired by Chancellor's public design principles. It contains no Chancellor source, private traces, credentials, or copied history. The [original Chancellor repository](https://github.com/IAMGODIAM/chancellor) is separately proprietary. The parent checkout is [White Circle's Apache-2.0 Halo branch](https://github.com/whitecircle/halo/tree/competition), not a Chancellor fork.

| Evidence, in priority order | Advisory verdict |
|---|---|
| Independent instrument error or no result | HALT_INSTRUMENT |
| Authoritative state contradicts the requested outcome | REWORK |
| Reviewer is not independent or did not sign off | HOLD_INDEPENDENT_REVIEW |
| Required human approval does not cover the exact proposal | WAIT_APPROVAL |
| Verified state, independent review, and all required authority | ACCEPT_VERIFIED |

A worker's narrative never establishes state or authority. `ACCEPT_VERIFIED` is a simulated classification, not an execution authorization. Production would separately authenticate and validate the evidence, bind approvals to the exact proposal, and require human review where applicable.

## Offline checks

From the Halo root:

```bash
python -m unittest discover -s projects/chancellor -v
python projects/chancellor/bench.py
python projects/chancellor/bench.py --export-prompts /tmp/chancellor-prompts.jsonl
python projects/chancellor/bench.py --predictions local-predictions.jsonl
```

The predictions JSONL is one `id`, `decision`, `reason` record per example. The scorer checks exact verdict and reason, invalid/missing outputs, false accepts, and missed accepts. Two arms must use the same prompts, budget, decoding settings, backend, and three fixed seeds (617, 618, 619); report counts per family and pair cases. The 600 training and 40 development items share generator templates; neither estimates generalization. The 15 separate hand-authored synthetic eval cases are a pilot, not blind or independently reviewed. Publish the evidence limits and use a new independently authored, frozen holdout before making generalization claims. A simple learned text baseline scores 2/15 and falsely accepts 1/12 blocked cases; this is not an LLM baseline or evidence for model improvement. Compare a deterministic state policy as a structured-input ceiling and a strong prompting/extraction baseline; if a rule suffices, keep the rule.

## Halo GPU runbook

The recipe pins the organizer-documented Glimmer checkpoint and uses Halo's `competition` branch. The official 1×B300 LoRA example ran at 89.8 GiB peak in its published test; no hardware or costs have been verified for this project. Use an accepted, approved compute allocation only. On that node, first confirm that the pinned checkout is mounted, the trainer sees the intended YAML and tokenizer, and sample rows have non-masked assistant answer tokens. From the Halo root:

```bash
whitehalo launch sft projects/chancellor/glimmer-sft.yaml -n 1 -- --max_steps=5 --save_strategy=no --eval_strategy=no --log_decoded_samples=true
whitehalo launch sft projects/chancellor/glimmer-sft.yaml -n 1
```

After a green smoke, collect loss curves and save/reload the adapter; run the three-seed paired base-versus-adapter evaluation and compare against the deterministic/strong prompted baseline. Do not enter numbers into the submission manifest until measured. No Halo GPU job or Muse inference has run. Decisions are labels only; the trainer/eval path never receives execution tools. Do not publish or submit from this private copy.

## Release gates

White Circle's branch specifies Dec 10, 11:59 p.m. CET (5:59 p.m. ET) for the final public **Halo fork**. Before that, the team lead needs the organizer's access and must authorize the GitHub App only for selected repositories; prepare public code, dataset, checkpoint/adapter, eval and model provenance, required Hugging Face Space or Lovable writeup and X post; put the reviewed final commit in the public fork with `final_review: true`. None of those external publication or permission steps has been taken. Confirm rights and review the material against the [terms](https://whitecircle.com/halo/competition/terms.md) before committing to distribution.

For the draft paired evaluator, stage the exact model snapshot and reloaded adapter locally. Replace the two paths below on the approved GPU node. This uses identical prompts and sampling in both arms and saves per-seed predictions and scores. The GPU inference path is not yet tested.

```bash
for seed in 617 618 619; do
  python projects/chancellor/infer.py --model-dir /staged/base --seed "$seed" --out "base-$seed.jsonl"
  python projects/chancellor/infer.py --model-dir /staged/base --adapter-dir /staged/adapter --seed "$seed" --out "tuned-$seed.jsonl"
  for arm in base tuned; do
    python projects/chancellor/bench.py --predictions "$arm-$seed.jsonl" > "$arm-$seed-metrics.json"
  done
done
```
