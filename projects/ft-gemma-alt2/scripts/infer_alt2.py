#!/usr/bin/env python3
"""alt2 Agent Failure-Mode Classifier eval inference harness (box-side).

Loads google/gemma-3-4b-it (local /ck/base) bare or with a LoRA adapter,
runs data/eval.jsonl (N=240) with the pinned system prompt
(prompts/system_prompt.txt, verbatim), GREEDY decoding (temperature 0,
per the frozen metric), seed per run, and writes one predictions JSONL
per seed: {"id", "output", "latency_s", "seed"}.

Usage (inside container, GPU 3):
  python3 /ck/scripts/infer_alt2.py --seed 617 --out /ck/runs/base-seed-617/preds.jsonl
  python3 /ck/scripts/infer_alt2.py --seed 617 --adapter /ck/checkpoints/alt2-seed617/checkpoint-72 --out /ck/runs/tuned-seed-617/preds.jsonl
"""
import argparse, json, random, time
from pathlib import Path

import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

ROOT = Path("/ck")
BASE = str(ROOT / "base")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    system_prompt = (ROOT / "prompts" / "system_prompt.txt").read_text()
    rows = [json.loads(l) for l in open(ROOT / "data" / "eval.jsonl")]
    assert len(rows) == 240, f"eval N={len(rows)}, expected 240"

    processor = AutoProcessor.from_pretrained(BASE, local_files_only=True)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        BASE, local_files_only=True, torch_dtype=torch.bfloat16)
    model = model.to("cuda").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.eval()
        print(f"adapter loaded: {args.adapter}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    n = 0
    with open(out_path, "w") as f:
        for i, r in enumerate(rows):
            msgs = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": r["text"]}]
            inputs = processor.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=True,
                return_tensors="pt")
            if torch.is_tensor(inputs):
                inputs = {"input_ids": inputs}
            inputs = {k: v.to("cuda") for k, v in inputs.items()
                      if torch.is_tensor(v)}
            t1 = time.monotonic()
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=[1, 106], pad_token_id=0)
            lat = time.monotonic() - t1
            gen = out[0][inputs["input_ids"].shape[1]:]
            text = processor.decode(gen, skip_special_tokens=True).strip()
            f.write(json.dumps({"id": f"eval-{i:03d}", "output": text,
                                "latency_s": round(lat, 3),
                                "seed": args.seed}) + "\n")
            n += 1
            if n % 50 == 0:
                print(f"  {n}/240 rows, {time.monotonic()-t0:.0f}s elapsed",
                      flush=True)
    print(f"wrote {out_path}: {n} rows in {time.monotonic()-t0:.1f}s "
          f"(seed {args.seed}, adapter={args.adapter})")


if __name__ == "__main__":
    main()
