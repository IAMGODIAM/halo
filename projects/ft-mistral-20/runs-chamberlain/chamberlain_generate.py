#!/usr/bin/env python3
"""Chamberlain independent re-run — #20 API Breaking-Change, TUNED arm only.

Written from scratch for the independent verification lane. Does NOT import
build_dataset / generate_predictions_box / eval.py. The prompt strings below
are reproduced from the frozen eval spec (MANIFEST-FROZEN.md / staging §1):
they are the frozen eval input, not code being re-verified. Everything else
— model loading, sampling, output parsing, scoring — is this lane's own
implementation.

Eval: eval.jsonl (300 rows, 100/class), seeds 617/618/619, temp 0.2,
top_p 0.95, max_new_tokens 128, tuned adapter only.
Modes: classify (300 rows/seed) and callsite (39 rows/seed).

Usage (inside the Halo image, /ck = coordinator lane, /ch = this lane):
  python3 chamberlain_generate.py --base /ck/base \
      --adapter /ck/checkpoints/api-breaking-ministral-3-8b/checkpoint-202 \
      --seed 617 --mode classify --out /ch/runs/tuned_seed617/predictions.jsonl
"""
import argparse
import json
import random
import sys
from pathlib import Path

LABELS = ("BREAKING", "NON-BREAKING", "NEW-FEATURE")

# --- frozen prompt text (verbatim from the frozen eval spec) -------------
CLASSIFY_TEMPLATE = (
    "You are an API compatibility classifier. Given one API changelog "
    "entry, classify the change and name the affected surface. Reply "
    "with exactly two lines and nothing else:\n"
    "CLASS: <BREAKING | NON-BREAKING | NEW-FEATURE>\n"
    "SURFACE: <METHOD> <path> :: <field>\n"
    "\nCHANGELOG:\n{diff}"
)

CALLSITE_TEMPLATE = (
    "You are an API migration assistant. Given an API change and a "
    "client call site that uses the old API, emit the minimal corrected "
    "call. Reply with exactly one line and nothing else:\n"
    "CORRECTED: <code>\n"
    "\nCHANGELOG:\n{diff}"
    "\n\nCALL SITE:\n{call_site}"
)


def prompt_for(row, mode):
    if mode == "callsite":
        return CALLSITE_TEMPLATE.format(diff=row["diff_text"],
                                        call_site=row["call_site"])
    return CLASSIFY_TEMPLATE.format(diff=row["diff_text"])


def load_rows(eval_path, mode):
    rows = [json.loads(line) for line in open(eval_path) if line.strip()]
    if mode == "callsite":
        rows = [r for r in rows if r.get("call_site")]
    return rows


def run_generation(base, adapter, rows, mode, seed, temperature, top_p,
                   max_tokens):
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    # Ministral-3 is a Mistral3ForConditionalGeneration checkpoint; the
    # generic causal-LM loader refuses its config, so load the concrete class.
    from transformers import Mistral3ForConditionalGeneration
    model = Mistral3ForConditionalGeneration.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    # Seed every RNG once per run (same sampling protocol as the frozen spec).
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    eos = tok.eos_token_id
    outputs = []
    for i, row in enumerate(rows):
        prompt = prompt_for(row, mode)
        encoded = tok(prompt, return_tensors="pt").to(model.device)
        prompt_len = encoded["input_ids"].shape[1]
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=eos,
            )
        new_tokens = generated[0][prompt_len:]
        text = tok.decode(new_tokens, skip_special_tokens=True)
        outputs.append({"id": row["id"], "prediction": text})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)} generated", flush=True)
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--mode", default="classify",
                    choices=["classify", "callsite"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_rows(args.eval, args.mode)
    print(f"mode={args.mode} seed={args.seed} rows={len(rows)} "
          f"temp={args.temperature} top_p={args.top_p} "
          f"max_new_tokens={args.max_tokens}", flush=True)
    outputs = run_generation(args.base, args.adapter, rows, args.mode,
                             args.seed, args.temperature, args.top_p,
                             args.max_tokens)
    assert len(outputs) == len(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for obj in outputs:
            f.write(json.dumps(obj) + "\n")
    print(f"wrote {len(outputs)} predictions to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
