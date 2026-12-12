#!/usr/bin/env python3
"""Probe alt2 prompt token lengths with the Gemma tokenizer (box-side).

Reads prompts/system_prompt.txt and renders full train rows through the
base chat template to verify max_length 1024 headroom (brief §4 fit probe).
"""
import json
from pathlib import Path

ROOT = Path("/ck")
system_prompt = (ROOT / "prompts" / "system_prompt.txt").read_text()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(ROOT / "base"), local_files_only=True)
print("system prompt tokens:", len(tok(system_prompt)["input_ids"]))

rows = [json.loads(l) for l in open(ROOT / "data" / "train.jsonl")]
lens = []
over512 = over1024 = 0
for r in rows:
    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": r["text"]},
            {"role": "assistant", "content": r["label"]}]
    ids = tok.apply_chat_template(msgs, tokenize=True)["input_ids"]
    lens.append(len(ids))
    over512 += len(ids) > 512
    over1024 += len(ids) > 1024
lens.sort()
print(f"rendered train rows: n={len(lens)} min={lens[0]} "
      f"p50={lens[len(lens)//2]} p90={lens[int(len(lens)*0.9)]} "
      f"max={lens[-1]} mean={sum(lens)/len(lens):.1f} "
      f"over512={over512} over1024={over1024}")

eval_rows = [json.loads(l) for l in open(ROOT / "data" / "eval.jsonl")]
elens = []
for r in eval_rows:
    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": r["text"]}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  tokenize=True)["input_ids"]
    elens.append(len(ids))
elens.sort()
print(f"rendered eval prompts: n={len(elens)} min={elens[0]} "
      f"p50={elens[len(elens)//2]} p90={elens[int(len(elens)*0.9)]} "
      f"max={elens[-1]} mean={sum(elens)/len(elens):.1f}")
