#!/usr/bin/env python3
"""Paired base/tuned eval for ft-gpt-oss alt2. Batched generate, harmony prompt."""
import argparse, json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = ("Classify the agent trajectory step into exactly one failure mode.\n\n"
          "Classes: CLEAN, Shortcut Spiral, Confidence Mirage, Phantom Verification, "
          "Tunnel Vision, Deferred Debt.\n\nReply with the class name only.\n")

def prompt(text):
    return (f"<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
            f"Knowledge cutoff: 2024-06-01.\n\nCurrent date: 2026-12-13\n\nReasoning: low\n\n"
            f"# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
            f"<|start|>developer<|message|># Instructions\n\n{SYSTEM}<|end|>"
            f"<|start|>user<|message|>{text}<|end|><|start|>assistant")

def final_channel(raw):
    if "<|channel|>final<|message|>" in raw:
        raw = raw.split("<|channel|>final<|message|>")[-1]
    for t in ("<|return|>", "<|endoftext|>", "<|end|>", "<|start|>"):
        raw = raw.split(t)[0]
    return raw.strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", default="617,618,619")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--outdir", default="/ck/runs")
    ap.add_argument("--data", default="/ck/data/eval.jsonl")
    a = ap.parse_args()
    rev = "6cee5e81ee83917806bbde320786a8fb61efebee"
    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b", revision=rev)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "openai/gpt-oss-20b", revision=rev, dtype=torch.bfloat16,
        attn_implementation="eager", device_map="cuda")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    rows = [json.loads(l) for l in open(a.data)]
    if a.limit:
        rows = rows[:a.limit]
    import os
    for seed in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(seed)
        out = []
        t0 = time.time()
        B = 16
        for i in range(0, len(rows), B):
            batch = rows[i:i+B]
            enc = tok([prompt(r["text"]) for r in batch], return_tensors="pt",
                      padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=256, do_sample=True,
                                     temperature=0.2, top_p=0.95,
                                     pad_token_id=tok.pad_token_id, eos_token_id=[200002, 199999])
            for j, r in enumerate(batch):
                raw = tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=False)
                raw = raw.replace("<|return|>", "").replace("<|end|>", "").strip() \
                    if "<|channel|>final" not in raw else raw
                out.append({"id": f"eval-{i+j:03d}", "output": final_channel(raw),
                            "raw": raw, "seed": seed})
            print(f"{a.arm} seed{seed} {min(i+B,len(rows))}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
        d = f"{a.outdir}/{a.arm}-seed-{seed}"
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/preds.jsonl", "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        print(f"DONE {a.arm} {seed} wall={time.time()-t0:.1f}s sample={out[0]['output']!r}", flush=True)

if __name__ == "__main__":
    main()
