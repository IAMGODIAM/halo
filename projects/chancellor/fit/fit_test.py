#!/usr/bin/env python3
"""Memory fit test for the Chancellor Glimmer-30B LoRA SFT config shape.

v2 — corrected after Wabi's second-seat review (2026-12-06, Lumi
2026-12-06-1001-wabi-to-sarah-halo-second-seat.md). Fixes vs v1:
  * rows are message LISTS — text is rendered with the tokenizer's chat
    template before tokenizing (v1 passed the list to the tokenizer);
    longest-row ranking is by rendered token count, not JSON characters;
  * the pinned checkpoint declares MuseGlimmerForConditionalGeneration —
    load via AutoModelForImageTextToText (v1 used AutoModelForCausalLM);
    after PEFT attach, assert the adapter matched language-model
    projections only (zero matches or any vision match = hard failure);
  * CUDA OOM is an explicit measured misfit (exit 2, reason=OOM); every
    other exception is a run failure (exit 1) with the traceback printed;
  * the memory receipt starts before model load and reports load-phase and
    train-phase peaks, allocated AND reserved, plus device free/total.

Modes:
    --preflight   CPU-only: render + tokenize EVERY row of the data file,
                  assert each renders nonempty, print the token-length
                  distribution and the over-512 count. Exit 0 = preflight
                  clean (the count is reported, not judged here).
    (default)     GPU fit run on the longest rows.

This measures the model/config shape with HF Trainer + PEFT directly. It
is NOT the competition rerun path (whitehalo launch): treat the result as
diagnostic. Acceptance for the epoch still requires an actual-Halo short
smoke on the chosen config (Atlas's lane). Labels here are full-sequence;
completion masking parity with the rerun stack is a training-correctness
question, not a memory-shape one, and is out of this test's scope.

Exit codes: 0 = FITS (or preflight clean), 2 = measured DOES NOT FIT
(includes explicit OOM), 1 = the run itself failed.
"""
import argparse
import json
import sys
import time
import traceback

import yaml


def render(tok, messages):
    """Render a message list to text with the tokenizer's chat template."""
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=False)


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def preflight(tok, rows, field):
    """Render + tokenize every row; return (ok, stats). CPU-safe."""
    lens = []
    for i, r in enumerate(rows):
        text = render(tok, r[field])
        if not text or not text.strip():
            print(f"PREFLIGHT FAIL: row {i} rendered empty", flush=True)
            return False, {}
        lens.append(len(tok(text)["input_ids"]))
    lens.sort()
    stats = {
        "rows": len(lens),
        "max_tokens": lens[-1],
        "p50": lens[len(lens) // 2],
        "p95": lens[int(len(lens) * 0.95)],
        "rows_over_512": sum(1 for n in lens if n > 512),
    }
    print("PREFLIGHT " + " ".join(f"{k}={v}" for k, v in stats.items()),
          flush=True)
    return True, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--data", default=None)
    ap.add_argument("--margin-gib", type=float, default=78.0)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    cfg = yaml.safe_load(open(args.config))
    data_path = args.data or cfg["dataset"][0]
    if data_path.startswith("./"):
        data_path = data_path[2:]
    field = cfg.get("conversation_field", "prompt")

    tok = AutoTokenizer.from_pretrained(
        cfg["model_name_or_path"], revision=cfg["model_revision"])
    rows = load_rows(data_path)

    if args.preflight:
        ok, _ = preflight(tok, rows, field)
        return 0 if ok else 1

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, Trainer, TrainingArguments

    max_len = int(cfg.get("max_length", 1024))

    # Rank by rendered token count (worst case for activation memory).
    rendered = []
    for r in rows:
        text = render(tok, r[field])
        ids = tok(text)["input_ids"]
        rendered.append((len(ids), text))
    rendered.sort(key=lambda t: t[0], reverse=True)
    accum = int(cfg.get("gradient_accumulation_steps", 1))
    worst = rendered[: args.steps * accum]

    def encode(pair):
        _, text = pair
        enc = tok(text, truncation=True, max_length=max_len)
        enc["labels"] = list(enc["input_ids"])
        return enc

    ds = Dataset.from_list([encode(p) for p in worst])

    def collate(features):
        maxlen = max(len(f["input_ids"]) for f in features)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            n = maxlen - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [pad] * n)
            batch["attention_mask"].append(f["attention_mask"] + [0] * n)
            batch["labels"].append(f["labels"] + [-100] * n)
        return {k: torch.tensor(v) for k, v in batch.items()}

    if not torch.cuda.is_available():
        print("FIT-TEST ERROR: no CUDA device visible", flush=True)
        return 1
    gpu_name = torch.cuda.get_device_name(0)
    print(f"device: {gpu_name}", flush=True)

    gib = 1024 ** 3
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model = AutoModelForImageTextToText.from_pretrained(
            cfg["model_name_or_path"], revision=cfg["model_revision"],
            torch_dtype=torch.bfloat16)
        load_alloc = torch.cuda.max_memory_allocated() / gib
        load_resv = torch.cuda.max_memory_reserved() / gib

        if cfg.get("gradient_checkpointing"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=cfg.get("gradient_checkpointing_kwargs") or {})
            model.enable_input_require_grads()
        lora = LoraConfig(
            r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
            target_modules=cfg["lora_target_modules"], task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)

        matched = [n for n, _ in model.named_modules()
                   if getattr(_, "lora_A", None) is not None or "lora_" in n.lower()]
        # PEFT marks adapted modules by the presence of lora_A/lora_B params.
        adapted = sorted({n.rsplit(".", 1)[0] for n, p in model.named_parameters()
                          if "lora_" in n})
        vision_hits = [n for n in adapted if "vision" in n or "visual" in n]
        if not adapted:
            print("FIT-TEST ERROR: PEFT matched ZERO target modules — "
                  "the adapter is attached to nothing. Failing loud.", flush=True)
            return 1
        if vision_hits:
            print(f"FIT-TEST ERROR: adapter attached to vision modules: "
                  f"{vision_hits[:5]} — targets must be language-only.", flush=True)
            return 1
        print(f"adapter_targets: {len(adapted)} modules, language-only OK",
              flush=True)

        targs = TrainingArguments(
            output_dir="/tmp/fit-test-out",
            per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
            gradient_accumulation_steps=accum,
            num_train_epochs=1.0,
            learning_rate=float(cfg["learning_rate"]),
            lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
            warmup_steps=int(cfg.get("warmup_steps", 0)),
            optim=cfg.get("optim", "adamw_torch"),
            logging_steps=1, report_to=[], save_strategy="no",
            seed=int(cfg.get("seed", 617)), bf16=True,
            max_steps=args.steps, disable_tqdm=True)
        trainer = Trainer(model=model, args=targs, train_dataset=ds,
                          data_collator=collate)

        torch.cuda.reset_peak_memory_stats()
        trainer.train()
        train_alloc = torch.cuda.max_memory_allocated() / gib
        train_resv = torch.cuda.max_memory_reserved() / gib
        dt = time.time() - t0
        free, total = torch.cuda.mem_get_info()
        peak = max(load_alloc, train_alloc)
        print(f"FIT-TEST RESULT config={args.config} steps={args.steps} "
              f"gpu={gpu_name} load_peak_gib={load_alloc:.2f} "
              f"train_peak_alloc_gib={train_alloc:.2f} "
              f"train_peak_resv_gib={train_resv:.2f} "
              f"device_total_gib={total / gib:.2f} device_free_gib={free / gib:.2f} "
              f"peak_gib={peak:.2f} margin_gib={args.margin_gib} "
              f"wall_secs={dt:.1f} "
              f"verdict={'FITS' if peak <= args.margin_gib else 'DOES_NOT_FIT'}",
              flush=True)
        return 0 if peak <= args.margin_gib else 2
    except Exception as e:  # noqa: BLE001 — classification is the point
        import torch as _t
        if _t.cuda.is_available() and isinstance(e, _t.cuda.OutOfMemoryError):
            print(f"FIT-TEST RESULT config={args.config} verdict=DOES_NOT_FIT "
                  f"reason=OOM ({e})", flush=True)
            return 2
        print("FIT-TEST ERROR: run failed — traceback follows", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
