#!/usr/bin/env python3
"""Eval driver for Harden — Production-Readiness Auditor (alt6, ft-mistral).

Runs the frozen eval split (eval.jsonl, 80 rows, 5 per each of the 16
checklist combinations) through a base or LoRA-tuned Ministral 3 8B model
and writes predictions for score.py.

Rendering: prompts are built with the tokenizer's apply_chat_template on a
single user message with NO system message — exactly the shape Halo renders
the train rows with (the hub chat template inserts its default system
prompt in both cases), so train-time and eval-time rendering match.

Inference (per the alt6 brief, frozen): GREEDY decoding, temperature 0,
max_new_tokens 64 (ample for a comma-separated checklist set).

Runs on the training box (needs torch + transformers + peft + GPU).

Usage (on the training box):
    python3 eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
        --revision fb3313d27dd71163eb24636a1845883489b542f2 \
        [--adapter /path/to/checkpoint] [--eval eval.jsonl] [--out predictions.jsonl]
    python3 score.py --eval eval.jsonl --pred predictions.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"

# Byte-identical to the instruction baked into train-conv.jsonl's user turns.
INSTRUCTION = (
    "Audit the code sample below against the 4-item production-readiness "
    "checklist: authz, indexes, rate_limit, monitoring. Reply with exactly "
    "the checklist items present, comma-separated in this order (authz, "
    "indexes, rate_limit, monitoring), or the single word none if none "
    "are present."
)


def build_prompt(tok, code):
    messages = [{"role": "user",
                 "content": INSTRUCTION + "\n\nCode:\n" + code}]
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=BASE_REVISION)
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter path (omit for base model).")
    ap.add_argument("--eval", default=str(HERE / "eval.jsonl"))
    ap.add_argument("--out", default=str(HERE / "predictions.jsonl"))
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    try:
        import torch
        from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
    except ImportError as e:  # noqa: BLE001 - environment gate, reported plainly
        print(f"ERROR: eval needs torch+transformers on the training box: {e}",
              file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("ERROR: no CUDA device visible; run on the training box.",
              file=sys.stderr)
        return 2

    rows = [json.loads(l) for l in Path(args.eval).read_text().splitlines()
            if l.strip()]
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    # Ministral-3-8B-Instruct-2512 is a multimodal (Mistral3) model: its config
    # class is NOT registered under AutoModelForCausalLM. Load via the proven
    # judge-lane class (infer_ministral.py: Mistral3ForConditionalGeneration).
    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.model, revision=args.revision,
        dtype=torch.bfloat16, device_map="auto",
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    out_lines = []
    for i, row in enumerate(rows):
        prompt = build_prompt(tok, row["code"])
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False,  # GREEDY, per the frozen metric
                pad_token_id=tok.eos_token_id,
            )
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:],
                          skip_special_tokens=True)
        out_lines.append(json.dumps(
            {"id": f"alt6-eval-{i + 1:04d}", "prediction": text},
            ensure_ascii=False))
    Path(args.out).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_lines)} predictions to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
