#!/usr/bin/env python3
"""8-K Event Classifier — LoRA SFT driver (TRL 1.19 SFTTrainer API).

Base: mistralai/Ministral-3-8B-Instruct-2512-BF16 @ fb3313d27d... (pinned).
Hyperparameters follow the proven ft-mistral judge lane for THIS base
(r64/alpha128, lr 1e-4 cosine, max_len 1024, eff batch 16, warmup 3),
with 2 epochs (classification, exact labels; the frozen metric does not
freeze hyperparameters — only metric / eval set / scorer / base are frozen).
LoRA targets: the ft-mistral language_model regex (vision tower excluded).
Usage: CUDA_VISIBLE_DEVICES=0 python3 train.py --seed 617
"""
import argparse, json
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

BASE = "models/Ministral-3-8B-Instruct-2512-BF16"
LORA_REGEX = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
              r"|mlp\.(gate_proj|up_proj|down_proj))")

def load_model():
    try:
        return AutoModelForCausalLM.from_pretrained(
            BASE, dtype=torch.bfloat16, attn_implementation="sdpa")
    except Exception as e:
        print(f"AutoModelForCausalLM failed ({e}); trying Mistral3ForConditionalGeneration",
              flush=True)
        from transformers import Mistral3ForConditionalGeneration
        return Mistral3ForConditionalGeneration.from_pretrained(
            BASE, dtype=torch.bfloat16, attn_implementation="sdpa")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    model = load_model()
    model.config.use_cache = False
    print("model class:", type(model).__name__, flush=True)
    print("lora regex:", LORA_REGEX, flush=True)

    ds = load_dataset("json", data_files="runs/sft_train.jsonl", split="train")
    print(f"train rows: {len(ds)}", flush=True)

    cfg = SFTConfig(
        output_dir=f"runs/adapter_seed{args.seed}",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        logging_steps=10,
        save_strategy="no",
        bf16=True,
        max_length=1024,
        packing=False,
        seed=args.seed,
        dataset_text_field="text",
        dataloader_num_workers=2,
        report_to=[],
    )
    peft_cfg = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05,
        target_modules=LORA_REGEX, task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                         peft_config=peft_cfg, processing_class=tok)
    res = trainer.train()
    print(f"train_runtime={res.metrics['train_runtime']:.1f}s "
          f"loss={res.metrics['train_loss']:.4f}", flush=True)
    trainer.save_model(f"runs/adapter_seed{args.seed}")
    tok.save_pretrained(f"runs/adapter_seed{args.seed}")
    print("adapter saved", flush=True)

if __name__ == "__main__":
    main()
