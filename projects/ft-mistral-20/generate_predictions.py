#!/usr/bin/env python3
"""Candidate #20 — prediction generation for the sealed eval set.

Reads eval.jsonl, builds prompts with build_dataset.build_prompt (the
single shared prompt format), generates with the model at temperature 0.2
(ft-mistral judge lane pattern), and writes one JSON object per line:
{"id": ..., "prediction": "<raw model output>"}.

Backends: vLLM if installed, else HuggingFace transformers. Neither is
installed on the build-prep box; this script runs on the training/run box.
It never touches train.jsonl and never writes to eval.jsonl.

Usage:
  python3 generate_predictions.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
      --seed 617 --temperature 0.2 --out runs/base_seed617/predictions.jsonl
  python3 generate_predictions.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
      --adapter runs/adapter_seed617 --seed 617 \
      --out runs/tuned_seed617/predictions.jsonl
  # call-site mode (secondary diagnostic):
  python3 generate_predictions.py --mode callsite --model <base> \
      --seed 617 --out runs/base_seed617/callsite.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_dataset import build_prompt, build_callsite_prompt  # noqa: E402

EVAL_PATH = HERE / "data" / "eval.jsonl"  # REPAIR 2026-12-12: filed copy pointed at HERE/eval.jsonl, which does not exist in-branch (data is under data/)


def load_eval(mode):
    rows = [json.loads(line) for line in open(EVAL_PATH)]
    if mode == "callsite":
        rows = [r for r in rows if r.get("call_site")]
    return rows


def build_prompts(rows, mode):
    if mode == "callsite":
        return [build_callsite_prompt(r) for r in rows]
    return [build_prompt(r) for r in rows]


def generate_vllm(model, adapter, prompts, seed, temperature, max_tokens, revision=None):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, seed=seed, revision=revision)
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                            seed=seed)
    if adapter:
        from vllm.lora.request import LoRARequest
        req = LoRARequest("adapter", 1, adapter)
        outs = llm.generate(prompts, params, lora_request=req)
    else:
        outs = llm.generate(prompts, params)
    return [o.outputs[0].text for o in outs]


def generate_hf(model, adapter, prompts, seed, temperature, max_tokens, revision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    try:
        m = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.bfloat16, device_map="auto", revision=revision)
    except ValueError:
        # Ministral-3 ships as Mistral3ForConditionalGeneration (multimodal
        # composite); the clean Halo image has no vLLM, so this HF path is
        # the judge rerun path. Same raw prompts, same decoding.
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map="auto", revision=revision)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    torch.manual_seed(seed)
    texts = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(m.device)
        with torch.no_grad():
            out = m.generate(**ids, max_new_tokens=max_tokens,
                             temperature=temperature, do_sample=True,
                             pad_token_id=tok.eos_token_id)
        texts.append(tok.decode(out[0][ids["input_ids"].shape[1]:],
                                skip_special_tokens=True))
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--revision", default=None, help="pinned base revision")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--mode", default="classify",
                    choices=["classify", "callsite"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_eval(args.mode)
    prompts = build_prompts(rows, args.mode)
    try:
        texts = generate_vllm(args.model, args.adapter, prompts, args.seed,
                              args.temperature, args.max_tokens, args.revision)
    except ImportError:
        texts = generate_hf(args.model, args.adapter, prompts, args.seed,
                            args.temperature, args.max_tokens, args.revision)
    assert len(texts) == len(rows), f"{len(texts)} != {len(rows)}"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r, t in zip(rows, texts):
            f.write(json.dumps({"id": r["id"], "prediction": t}) + "\n")
    print(f"wrote {len(rows)} predictions to {out} "
          f"(mode={args.mode}, seed={args.seed})")


if __name__ == "__main__":
    sys.exit(main())
