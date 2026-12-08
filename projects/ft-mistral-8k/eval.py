#!/usr/bin/env python3
"""8-K Event Classifier — batched eval (base or LoRA-tuned Ministral 3 8B).

Frozen generation params: temperature 0.2, top_p 0.95, do_sample True,
max_new_tokens 32. One arm = one (model, sampling seed) pair.
Prompt render: same pinned system message as build_sft.py (train/eval parity).

Usage:
  python3 eval.py --base models/Ministral-3-8B-Instruct-2512-BF16 \
      --seed 617 --out runs/base_seed617.jsonl
  python3 eval.py --base models/Ministral-3-8B-Instruct-2512-BF16 \
      --adapter runs/adapter_seed617 --seed 617 --out runs/tuned_seed617.jsonl
Writes predictions JSONL + <out>.score.json (accuracy, macro-F1,
per-class recall, invalid count). N=300.
"""
import argparse, json, re, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

LABELS = ["earnings", "leadership change", "acquisition", "bankruptcy", "other"]
PINNED_SYSTEM = "Classify the filing event. Answer with exactly one label."

def parse_label(raw):
    t = raw.lower()
    t = re.sub(r"```", " ", t)
    for lab in ["leadership change", "earnings", "acquisition", "bankruptcy", "other"]:
        if re.search(r"\b" + re.escape(lab) + r"\b", t):
            return lab
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.base, dtype=torch.bfloat16, device_map={"": "cuda:0"})
    except Exception as e:
        print(f"AutoModelForCausalLM failed ({e}); trying Mistral3ForConditionalGeneration",
              flush=True)
        from transformers import Mistral3ForConditionalGeneration
        model = Mistral3ForConditionalGeneration.from_pretrained(
            args.base, dtype=torch.bfloat16, device_map={"": "cuda:0"})
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = [json.loads(l) for l in open("data/eval.jsonl") if l.strip()]
    assert len(rows) == 300, f"eval set must be N=300, got {len(rows)}"
    prompts = []
    for r in rows:
        msgs = [{"role": "system", "content": PINNED_SYSTEM},
                {"role": "user", "content": r["prompt"]}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True))
    assert all(PINNED_SYSTEM in p for p in prompts)

    preds = []
    for i in range(0, len(rows), args.batch):
        chunk = prompts[i:i + args.batch]
        enc = tok(chunk, return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=32, do_sample=True,
                                 temperature=0.2, top_p=0.95,
                                 pad_token_id=tok.pad_token_id)
        for j, ids in enumerate(out):
            gen = ids[enc["input_ids"].shape[1]:]
            raw = tok.decode(gen, skip_special_tokens=True)
            preds.append(raw)
        print(f"  generated {min(i+args.batch, len(rows))}/{len(rows)}", flush=True)

    recs = []
    for r, raw in zip(rows, preds):
        pred = parse_label(raw)
        recs.append({"id": r["id"], "gold": r["label"], "raw": raw,
                     "pred": pred, "correct": pred == r["label"]})
    with open(args.out, "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")

    n = len(recs)
    acc = sum(r["correct"] for r in recs) / n
    invalid = sum(1 for r in recs if r["pred"] is None)
    f1s, recalls = {}, {}
    for lab in LABELS:
        tp = sum(1 for r in recs if r["gold"] == lab and r["pred"] == lab)
        fp = sum(1 for r in recs if r["gold"] != lab and r["pred"] == lab)
        fn = sum(1 for r in recs if r["gold"] == lab and r["pred"] != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[lab] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        recalls[lab] = rec
    macro_f1 = sum(f1s.values()) / len(LABELS)
    score = {"n": n, "seed": args.seed, "adapter": args.adapter or "base",
             "accuracy": acc, "macro_f1": macro_f1,
             "per_class_f1": f1s, "per_class_recall": recalls,
             "invalid": invalid}
    with open(args.out + ".score.json", "w") as f:
        json.dump(score, f, indent=2)
    print(json.dumps(score, indent=2))

if __name__ == "__main__":
    main()
