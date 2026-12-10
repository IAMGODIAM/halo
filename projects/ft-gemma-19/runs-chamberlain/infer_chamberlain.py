#!/usr/bin/env python3
"""Chamberlain independent re-run — Recon #19 LogSqueezer, tuned adapter only.

Written fresh by the Chamberlain second seat. Follows the documented
#14/#17 pattern (Gemma3ForConditionalGeneration, pinned system prompt via
chat template with startup pin proof, temp 0.2, top_p 1.0, eos [1, 106],
max 512 new tokens) WITHOUT copying or importing the coordinator's
scripts/infer_logsqueezer.py.

Differences from the coordinator's script (own implementation):
- Own module layout, helper names, and CLI (--adapter is required here;
  this script runs tuned only, by design).
- Creates its own output parent directories (the coordinator's script did
  not — it opened outputs with 'x' and failed until dirs were pre-made).
- Own assistant-span extraction (same documented semantics: cut at
  <end_of_turn> / </s>, strip a leading <start_of_turn>model marker).
- Writes predictions.jsonl only (no .raw companion file).

Usage (on the box, inside the halo:blackwell-1.3.0 container, lane at /ck):
  python3 scripts/infer_chamberlain.py --adapter /ck/checkpoints/logsqueezer-gemma-3-4b/checkpoint-36 \
      --seed 617 --out runs-chamberlain/tuned_seed617/predictions.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

PIN_PROBE_USER = "Pin probe. Answer with exactly two lines: VERDICT: MATCH and EVIDENCE: L1."
END_MARKERS = ("<end_of_turn>", "</s>", "<eos>")


def read_prompts(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows


def prove_pin(tokenizer, pinned_system):
    """Startup pin proof: the chat template must honour the explicit system message.

    Renders the probe with the pinned system message and without one.
    Exits non-zero unless (a) the pinned text appears in the pinned render
    and (b) the two renders differ.
    """
    with_pin = tokenizer.apply_chat_template(
        [{"role": "system", "content": pinned_system},
         {"role": "user", "content": PIN_PROBE_USER}],
        add_generation_prompt=True, tokenize=False)
    without_pin = tokenizer.apply_chat_template(
        [{"role": "user", "content": PIN_PROBE_USER}],
        add_generation_prompt=True, tokenize=False)
    if pinned_system not in with_pin:
        print("FATAL: pinned system prompt absent from rendered prompt", file=sys.stderr)
        sys.exit(2)
    if with_pin == without_pin:
        print("FATAL: pinned and unpinned renders identical; template ignores system message",
              file=sys.stderr)
        sys.exit(2)
    return True


def assistant_span(decoded):
    """Cut the assistant span at the first end marker; drop a leading model turn marker."""
    span = decoded
    for marker in END_MARKERS:
        cut = span.find(marker)
        if cut != -1:
            span = span[:cut]
    model_marker = "<start_of_turn>model"
    if model_marker in span:
        span = span.rsplit(model_marker, 1)[-1]
    return span.strip()


def main():
    parser = argparse.ArgumentParser(description="Chamberlain independent generation, tuned only")
    parser.add_argument("--base", type=Path, default=Path("/ck/base"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=Path,
                        default=Path(__file__).resolve().parent.parent / "data" / "eval-prompts.jsonl")
    args = parser.parse_args()

    if not args.base.is_dir():
        parser.error(f"base directory missing: {args.base}")
    if not args.adapter.is_dir():
        parser.error(f"adapter directory missing: {args.adapter}")
    adapter_files = {p.name for p in args.adapter.iterdir()}
    if "adapter_config.json" not in adapter_files or not (
            {"adapter_model.safetensors", "adapter_model.bin"} & adapter_files):
        parser.error(f"adapter directory lacks config/weights: {args.adapter}")

    rows = read_prompts(args.prompts)
    assert len(rows) == 60, f"expected 60 prompts, got {len(rows)}"
    pinned = rows[0]["system"]
    assert len(pinned) == 377, f"pinned system {len(pinned)} chars, expected 377"
    assert all(r["system"] == pinned for r in rows), "prompt rows disagree on system"
    assert all(abs(float(r.get("temperature", 0.2)) - 0.2) < 1e-9 for r in rows), \
        "prompt temperature != 0.2"

    import torch
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, set_seed

    if not torch.cuda.is_available():
        parser.error("no CUDA GPU available")
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    prove_pin(tokenizer, pinned)

    model = Gemma3ForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, local_files_only=True).to("cuda")
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    with args.out.open("w") as out_f, torch.inference_mode():
        for row in rows:
            messages = [{"role": "system", "content": row["system"]},
                        {"role": "user", "content": row["user"]}]
            rendered = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            if pinned not in rendered:
                print(f"FATAL: pinned system prompt missing from render for {row['id']}",
                      file=sys.stderr)
                sys.exit(2)
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to("cuda")
            t0 = time.time()
            generated_ids = model.generate(
                **inputs, max_new_tokens=512, do_sample=True,
                temperature=0.2, top_p=1.0, eos_token_id=[1, 106])
            latency = time.time() - t0
            decoded = tokenizer.decode(
                generated_ids[0, inputs["input_ids"].shape[1]:],
                skip_special_tokens=False)
            answer = assistant_span(decoded)
            out_f.write(json.dumps({"id": row["id"], "prediction": answer,
                                    "latency_s": round(latency, 3),
                                    "seed": args.seed}) + "\n")
    wall = time.time() - t_start
    print(json.dumps({"base": str(args.base), "adapter": str(args.adapter),
                      "seed": args.seed, "prompts": str(args.prompts),
                      "pin_verified": True, "n_cases": len(rows),
                      "wall_s": round(wall, 2)}, indent=2))


if __name__ == "__main__":
    main()
