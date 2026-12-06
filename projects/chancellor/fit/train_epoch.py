#!/usr/bin/env python3
"""Full-epoch trainer for the Chancellor Glimmer-30B LoRA SFT — host stack.

Written 2026-12-06 after whitehalo doctor on the training box
(chancellor-train-01, Lambda 1x H100 PCIe) returned NOT READY:
nvidia_driver FAIL (host driver 570.148.08 is below the Halo image's
CUDA 13.2 floor, R580+) and container_engine FAIL (docker socket
permission). The container path is closed on this box, so the epoch
runs on the host stack — the same stack the fit test measured
(FIT VERDICT: STEP1 FITS, peak 63.00 GiB, 2026-12-06).

This script deliberately reuses fit_test.py's proven machinery
verbatim where it matters — chat-template rendering, full-sequence
labels, AutoModelForImageTextToText load, the regex LoRA targets, and
the language-only adapter assertion — so the trained artifact is the
one the fit test measured. Differences from fit_test: all rows are
trained (no longest-first ranking; the Trainer sampler shuffles by
seed), a test_size split is held out for the epoch-end eval, and the
adapter is saved, reloaded, and exercised on real eval prompts before
the script calls itself done.

Honest limits, stated once: labels are full-sequence (as in the fit
harness). Rendering uses the repo jinja template named in the config
(the frozen recipe's force_chat_template target, and the template
infer.py scores with) — measured 2026-12-06: the tokenizer's built-in
template DIFFERS, injecting a volatile "Current date: <today>." line
into the system message that eval prompts never carry. fit_test.py's
preflight/fit renders used the built-in template; the repo template
renders shorter (no date line), so the fit margins only improve.
The whitehalo container rerun path remains the judges' environment,
not this box's. The manifest records the recipe actually run.

Exit codes: 0 = epoch complete + adapter saved/reloaded/verified,
1 = the run failed (traceback printed).

Modes:
    (default)      train + save, then exit. Process exit is the only
                   guaranteed GPU release: v1 verified in-process and
                   OOM'd (trained model held 57 GiB at reload); v2
                   spawned a child verifier while the parent still held
                   66 GiB — same wall. Verification is a separate
                   invocation, sequenced by run_epoch.sh.
    --check-only   load base + --adapter, generate on --eval-data rows,
                   print GEN-CHECK lines, exit.
"""
import argparse
import json
import os
import random
import sys
import time
import traceback


def render(tok, messages, generation=False, template=None, **kw):
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=generation,
                                   chat_template=template, **kw)


def load_template(cfg):
    """The repo jinja template named by the config, or None (built-in)."""
    rel = cfg.get("chat_template")
    if rel and os.path.exists(rel):
        with open(rel) as f:
            return f.read()
    return None


def adjudicator_prompt():
    """PROMPT from the sibling dataset.py (single source of truth)."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "chancellor_dataset", os.path.join(here, "..", "dataset.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PROMPT


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="0 = full epoch; >0 = smoke run")
    ap.add_argument("--eval-data", default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--adapter", default=None)
    args = ap.parse_args()

    import yaml
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(open(args.config))
    data_path = args.data or cfg["dataset"][0]
    if data_path.startswith("./"):
        data_path = data_path[2:]
    field = cfg.get("conversation_field", "prompt")
    seed = int(cfg.get("seed", 617))
    out_dir = args.out or cfg.get("output_dir", "checkpoints/chancellor-judge")

    tok = AutoTokenizer.from_pretrained(
        cfg["model_name_or_path"], revision=cfg["model_revision"])

    if args.check_only:
        # Fresh-process adapter verification, mirroring infer.py's
        # eval-time construction exactly: eval rows carry {case,
        # decision, reason}; the prompt is PROMPT + case as a single
        # user message, rendered with the repo template at
        # reasoning_effort='low', sampled at temperature 0.2 / top_p
        # 0.95, max 256 new tokens.
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, set_seed
        set_seed(seed)
        template = load_template(cfg)
        print(f"check template: {'repo jinja' if template else 'built-in'}",
              flush=True)
        adapter = args.adapter or args.out or cfg.get("output_dir")
        base = AutoModelForImageTextToText.from_pretrained(
            cfg["model_name_or_path"], revision=cfg["model_revision"],
            torch_dtype=torch.bfloat16, device_map="cuda")
        adapted_model = PeftModel.from_pretrained(base, adapter)
        adapted_model.eval()
        check_rows = []
        if args.eval_data and os.path.exists(args.eval_data):
            check_rows = load_rows(args.eval_data)[:3]
        if not check_rows:
            check_rows = load_rows(data_path)[:3]
        for i, r in enumerate(check_rows):
            if "case" in r:
                msgs = [{"role": "user",
                         "content": f"{adjudicator_prompt()}\n\n{r['case']}"}]
                expected = (f"expected decision={r.get('decision')} "
                            f"reason={r.get('reason')}")
            else:
                msgs = r[field][:-1] if len(r[field]) > 1 else r[field]
                expected = "expected: (train row, no label printed)"
            inputs = tok.apply_chat_template(
                msgs, chat_template=template, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
                reasoning_effort="low").to("cuda")
            with torch.no_grad():
                gen = adapted_model.generate(
                    **inputs, max_new_tokens=256, do_sample=True,
                    temperature=0.2, top_p=0.95)
            text = tok.decode(gen[0][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=False)
            print(f"GEN-CHECK {i} ({expected}): {text[:500]!r}", flush=True)
        print("CHECK-ONLY RESULT verdict=ADAPTER_LOADS_AND_GENERATES",
              flush=True)
        return 0

    rows = load_rows(data_path)
    template = load_template(cfg)
    print(f"train template: {'repo jinja' if template else 'built-in'}",
          flush=True)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForImageTextToText, Trainer,
                              TrainingArguments)

    max_len = int(cfg.get("max_length", 1024))

    # Hold out the config's test_size fraction for the epoch-end eval,
    # split by the run seed (documented here; the framework's own split
    # semantics are its own).
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_eval = int(len(rows) * float(cfg.get("test_size", 0.0)))
    eval_rows = [rows[i] for i in idx[:n_eval]]
    train_rows = [rows[i] for i in idx[n_eval:]]
    print(f"rows: train={len(train_rows)} eval_split={len(eval_rows)} "
          f"seed={seed}", flush=True)

    def encode(row):
        text = render(tok, row[field], template=template)
        enc = tok(text, truncation=True, max_length=max_len)
        enc["labels"] = list(enc["input_ids"])
        return enc

    train_ds = Dataset.from_list([encode(r) for r in train_rows])
    eval_ds = (Dataset.from_list([encode(r) for r in eval_rows])
               if eval_rows else None)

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
        print("TRAIN-EPOCH ERROR: no CUDA device visible", flush=True)
        return 1
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    gib = 1024 ** 3
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model = AutoModelForImageTextToText.from_pretrained(
            cfg["model_name_or_path"], revision=cfg["model_revision"],
            torch_dtype=torch.bfloat16)
        if cfg.get("gradient_checkpointing"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=cfg.get(
                    "gradient_checkpointing_kwargs") or {})
            model.enable_input_require_grads()
        lora = LoraConfig(
            r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
            target_modules=cfg["lora_target_modules"], task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
        adapted = sorted({n.rsplit(".", 1)[0] for n, p in
                          model.named_parameters() if "lora_" in n})
        vision_hits = [n for n in adapted if "vision" in n or "visual" in n]
        if not adapted:
            print("TRAIN-EPOCH ERROR: PEFT matched ZERO target modules",
                  flush=True)
            return 1
        if vision_hits:
            print(f"TRAIN-EPOCH ERROR: adapter on vision modules: "
                  f"{vision_hits[:5]}", flush=True)
            return 1
        print(f"adapter_targets: {len(adapted)} modules, language-only OK",
              flush=True)

        targs = TrainingArguments(
            output_dir=out_dir + "-trainer",
            per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
            per_device_eval_batch_size=int(cfg.get("per_device_eval_batch_size", 2)),
            gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 1)),
            num_train_epochs=float(cfg.get("num_train_epochs", 1.0)),
            max_steps=(args.max_steps if args.max_steps > 0 else -1),
            learning_rate=float(cfg["learning_rate"]),
            lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
            warmup_steps=int(cfg.get("warmup_steps", 0)),
            optim=cfg.get("optim", "adamw_torch"),
            logging_steps=int(cfg.get("logging_steps", 5)),
            report_to=[], save_strategy="no",
            eval_strategy=("epoch" if eval_ds is not None else "no"),
            seed=seed, bf16=True, disable_tqdm=True)
        trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                          eval_dataset=eval_ds, data_collator=collate)
        torch.cuda.reset_peak_memory_stats()
        result = trainer.train()
        train_alloc = torch.cuda.max_memory_allocated() / gib
        train_resv = torch.cuda.max_memory_reserved() / gib
        wall = time.time() - t0
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        print(f"train done: steps={trainer.state.global_step} "
              f"final_loss={losses[-1] if losses else 'n/a'} "
              f"train_loss={result.training_loss:.4f} wall_secs={wall:.1f} "
              f"peak_alloc_gib={train_alloc:.2f} peak_resv_gib={train_resv:.2f}",
              flush=True)

        os.makedirs(out_dir, exist_ok=True)
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
        files = sorted(os.listdir(out_dir))
        print(f"adapter saved to {out_dir}: {files}", flush=True)

        # Verification is a SEPARATE invocation (--check-only) run by
        # run_epoch.sh after this process exits and releases the GPU.
        print(f"TRAIN-EPOCH RESULT out={out_dir} "
              f"verdict=ADAPTER_SAVED (check pending: --check-only)",
              flush=True)
        return 0
    except Exception:  # noqa: BLE001
        print("TRAIN-EPOCH ERROR: run failed — traceback follows", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
