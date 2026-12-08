"""Candidate #13 — LoRA SFT driver (TRL SFTTrainer API, TRL 1.14.2).
Same frozen hyperparameters as train.sh / MANIFEST-FROZEN.md; the CLI
(`trl sft --dataset_name <local .jsonl>`) cannot load a local file in
TRL 1.14.2 (it treats the path as a Hub id), so the identical config is
run through the SFTTrainer API instead. Hyperparameters unchanged:
r16/a32/dropout 0.05, lr 2e-4 cosine, warmup_steps 17 (= 0.03 x 564),
2 epochs, batch 8 x accum 2, bf16, max_len 1024, seed 617, language-
model-only LoRA regex (proven Ministral/Gemma pattern on this box).
"""
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE = "./base"
OUT = "runs/adapter_seed617"

tok = AutoTokenizer.from_pretrained(BASE)
ds = load_dataset("json", data_files="runs/sft_train.jsonl")["train"]
print(f"train rows: {len(ds)}", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map="auto")
print("model class:", type(model).__name__, flush=True)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
)
cfg = SFTConfig(
    output_dir=OUT,
    num_train_epochs=2,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=17,
    logging_steps=10,
    save_strategy="no",
    bf16=True,
    max_length=1024,
    packing=False,
    dataset_text_field="text",
    seed=617,
    report_to="none",
)
trainer = SFTTrainer(
    model=model, args=cfg, train_dataset=ds,
    peft_config=lora, processing_class=tok,
)
res = trainer.train()
print("train_result:", res, flush=True)
trainer.save_model(OUT)
tok.save_pretrained(OUT)
print("saved adapter to", OUT, flush=True)
