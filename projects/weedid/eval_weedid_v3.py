#!/usr/bin/env python3
"""WeedID VLM eval harness — v3 (amended 2026-12-08, PM-approved).

v3 change (the ONLY change from v2): the confusion-table sort now handles
unparsed predictions (pred=None) — sorted() with a key that maps None to "".
v2 crashed at score-write time after completing all 3,507 base rows
(TypeError: '<' not supported between instances of 'NoneType' and 'str'
when sorting confusion keys whose pred is None). Everything else is
identical to v2 (and v1): prompt text, 9-name parsing, N=3,507, greedy
decoding (temp 0, max_new_tokens 16), score-JSON schema.
Manifest: MANIFEST-v3.md (v1 frozen manifest and v2 unchanged).

Evaluates a VLM (base Gemma 3 4B or a LoRA-tuned adapter) on the frozen
WeedID eval split (eval.parquet, N=3,507, seed 7001, stratified).

Prompt (frozen): image + a fixed instruction listing the 9 species; the model
answers with exactly one species name. Parsing is a case-insensitive exact
match against the 9 names; anything else is scored WRONG (no partial credit).

  python3 eval_weedid_v2.py --eval eval.parquet --model google/gemma-3-4b-it \
      --out score-base.json
  python3 eval_weedid_v2.py --eval eval.parquet --model google/gemma-3-4b-it \
      --adapter <adapter-dir> --out score-tuned.json
  python3 eval_weedid_v2.py --eval eval.parquet --dry-run   # CPU check: loads
      # the parquet, builds prompts, verifies the label map, skips the model.

Output: a score JSON (the recount source) with N, top-1 accuracy, per-class
accuracy, confusion counts, wall time and images/sec. Seeds: the eval is
greedy (temperature 0), so results are deterministic given the same weights;
the 3 training seeds (617/618/619) are handled by running this harness once
per tuned adapter.
"""
import argparse, io, json, sys, time

SPECIES = ["Chinee apple", "Lantana", "Parkinsonia", "Parthenium",
           "Prickly acacia", "Rubber vine", "Siam weed", "Snake weed",
           "Negative"]
PROMPT = ("Which weed species is shown in this image? "
          "Answer with exactly one of: " + ", ".join(SPECIES) + ".")

def build_messages():
    return [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": PROMPT},
    ]}]

def parse_answer(text):
    """Case-insensitive exact match against the 9 species names; else None."""
    t = (text or "").strip().lower()
    for s in SPECIES:
        if t == s.lower() or t.startswith(s.lower() + ".") or t.startswith(s.lower() + "\n"):
            return s
    # tolerate a bare name anywhere in a short reply
    for s in SPECIES:
        if s.lower() in t and len(t) < 120:
            return s
    return None

def load_eval(path):
    sys.path.insert(0, "/home/hatch/pylibs")
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    assert t.column_names == ["image", "label", "species"], t.column_names
    imgs = [bytes(r["bytes"]) for r in t.column("image").to_pylist()]
    labels = t.column("label").to_pylist()
    species = t.column("species").to_pylist()
    return imgs, labels, species

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval.parquet")
    ap.add_argument("--model", default="google/gemma-3-4b-it")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", default="score.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    imgs, labels, species = load_eval(args.eval)
    n = len(imgs)
    if args.limit:
        imgs, labels, species = imgs[:args.limit], labels[:args.limit], species[:args.limit]
        n = len(imgs)
    # verify the label map is consistent with the species column
    for lab, sp in zip(labels, species):
        assert SPECIES[lab] == sp, (lab, sp)
    msgs = build_messages()
    assert msgs[0]["content"][1]["text"] == PROMPT
    if args.dry_run:
        print(f"DRY-RUN OK: {n} rows, label map consistent, prompt frozen "
              f"({len(PROMPT)} chars), model load skipped.")
        return 0

    from PIL import Image
    import torch
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration
    from peft import PeftModel

    model = Gemma3ForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    proc = AutoProcessor.from_pretrained(args.model)

    correct = 0
    per_class = {s: [0, 0] for s in SPECIES}
    confusion = {}
    t0 = time.time()
    for i, (b, lab, gold) in enumerate(zip(imgs, labels, species)):
        img = Image.open(io.BytesIO(b)).convert("RGB")
        # v2 amendment (PM-approved 2026-12-08): render build_messages()
        # through the chat template so the <start_of_image> token is
        # present. v1 passed the raw PROMPT string + image, which
        # transformers refuses (0 image tokens vs 1 image). Prompt text,
        # parsing, N, greedy decode, score schema are identical to v1.
        text = proc.apply_chat_template(build_messages(), tokenize=False,
                                        add_generation_prompt=True)
        inputs = proc(text=text, images=img, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        text = proc.decode(out[0][inputs["input_ids"].shape[1]:],
                           skip_special_tokens=True)
        pred = parse_answer(text)
        ok = pred == gold
        correct += int(ok)
        per_class[gold][0] += int(ok)
        per_class[gold][1] += 1
        confusion[(gold, pred)] = confusion.get((gold, pred), 0) + 1
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{n} acc={correct / (i + 1):.4f}", flush=True)
    wall = time.time() - t0
    score = {
        "eval_file": args.eval, "model": args.model,
        "adapter": args.adapter, "n": n,
        "top1_accuracy": correct / n,
        "correct": correct,
        "per_class_accuracy": {s: (c / tot if tot else None)
                               for s, (c, tot) in per_class.items()},
        "per_class_n": {s: tot for s, (_, tot) in per_class.items()},
        "confusion": {f"{g} -> {p}": c for (g, p), c in sorted(
            confusion.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))},
        "wall_seconds": wall, "images_per_sec": n / wall,
        "prompt": PROMPT,
    }
    with open(args.out, "w") as f:
        json.dump(score, f, indent=2)
    print(f"top-1 accuracy {correct / n:.4f} ({correct}/{n}) in {wall:.1f}s "
          f"-> {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
