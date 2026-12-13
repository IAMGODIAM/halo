#!/usr/bin/env python3
"""Candidate #15 — prediction generation for the sealed eval set.

Reads data/eval.jsonl, builds prompts with generate_dataset.build_prompt
(the single shared prompt format), generates with the model at
temperature 0.2 (ft-mistral judge lane pattern), and writes one JSON object
per line: {"id": ..., "prediction": "<raw model output>"}.

Backends: vLLM if installed, else HuggingFace transformers. Neither is
installed on the build-prep box; this script runs on the training/run box.
It never touches data/train.jsonl and never writes to data/eval.jsonl.

Usage:
  python3 generate_predictions.py --model google/gemma-3-4b-it \
      --seed 617 --temperature 0.2 --out runs/base_seed617/predictions.jsonl
  python3 generate_predictions.py --model google/gemma-3-4b-it \
      --adapter runs/adapter_seed617 --seed 617 \
      --out runs/tuned_seed617/predictions.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_dataset import build_prompt  # noqa: E402

EVAL_PATH = HERE / "data" / "eval.jsonl"


def load_eval():
    return [json.loads(line) for line in open(EVAL_PATH)]


def generate_vllm(model, adapter, prompts, seed, temperature, max_tokens,
                  revision=None):
    from vllm import LLM, SamplingParams
    kwargs = {"revision": revision} if revision else {}
    llm = LLM(model=model, seed=seed, **kwargs)
    if adapter:
        from vllm.lora.request import LoRARequest
        req = LoRARequest("adapter", 1, adapter)
        params = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                                seed=seed)
        outs = llm.generate(prompts, params, lora_request=req)
    else:
        params = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                                seed=seed)
        outs = llm.generate(prompts, params)
    return [o.outputs[0].text for o in outs]


def generate_hf(model, adapter, prompts, seed, temperature, max_tokens,
                revision=None, adapter_revision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    m = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, torch_dtype=torch.bfloat16,
        device_map="auto")
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter, revision=adapter_revision)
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
    ap.add_argument("--revision", default=None,
                    help="HF revision pin for --model (ignored for local dirs)")
    ap.add_argument("--adapter-revision", default=None,
                    help="HF revision pin for --adapter")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_eval()
    prompts = [build_prompt(r) for r in rows]
    try:
        import vllm  # noqa: F401
        texts = generate_vllm(args.model, args.adapter, prompts, args.seed,
                              args.temperature, args.max_tokens,
                              revision=args.revision)
    except ImportError:
        texts = generate_hf(args.model, args.adapter, prompts, args.seed,
                            args.temperature, args.max_tokens,
                            revision=args.revision,
                            adapter_revision=args.adapter_revision)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for row, text in zip(rows, texts):
            f.write(json.dumps({"id": row["id"], "prediction": text}) + "\n")
    print(f"wrote {len(rows)} predictions to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
