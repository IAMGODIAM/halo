"""Fit test for the Nemotron judge LoRA.

Port of the ft-meta Chancellor fit/fit_test.py (Sarah, IAMGODIAM/halo
projects/chancellor/fit/fit_test.py) to NVIDIA Nemotron 3.5 Lightning.

Exit codes — the same discipline as the Glimmer fit test, unchanged:
    0 = FITS on this GPU with the safety margin
    2 = DOES_NOT_FIT (or a fit-precondition failed — the machine is the
        wrong shape for this recipe)
    1 = the test itself failed (loader, template, adapter check, I/O)

The fit test says only whether the model + the recipe fit on this GPU
at the configured micro-batch with gradient checkpointing on. It is
not a quality probe and it does not tell the judges anything about
the score; that is what the paired eval is for.

The only load-bearing difference from the Glimmer fit test: the
model class is AutoModelForCausalLM (NemotronHForCausalLM), the
template is the project's pinned nemotron-chat.jinja rendered with
enable_thinking=False, and the adapter check asserts attention AND
Mamba-mixer targets and no mtp/vision hits.
"""
import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import load, PROMPT  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--root', type=Path, default=Path('.').resolve())
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--margin', type=float, default=78.0,
                   help='GB of GPU memory to hold in reserve (H100 PCIe = 78.0 GiB usable)')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--no-preflight', action='store_true')
    return p.parse_args()


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def preflight(cfg, root, verbose=True):
    """STEP 0: fit preflight — do the data adapt, and how long are they?

    A preflight failure is a DOES_NOT_FIT (exit 2), not a test failure:
    the machine is the wrong shape for this recipe.
    """
    from transformers import AutoTokenizer
    rows = load(root / 'projects/chancellor-nemotron/data/train.jsonl')
    if not rows:
        print('FIT-FAIL: train.jsonl is empty')
        return 2
    template_path = root / (cfg.get('chat_template') or 'projects/chancellor-nemotron/nemotron-chat.jinja')
    if not template_path.exists():
        print(f'FIT-FAIL: chat template not found: {template_path}')
        return 2
    template = template_path.read_text()
    tok = AutoTokenizer.from_pretrained(
        cfg['model_name_or_path'], revision=cfg.get('model_revision'),
        local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = cfg.get('pad_token', '<unk>')
    lens = []
    for r in rows:
        text = tok.apply_chat_template(
            [{'role': 'user', 'content': f"{PROMPT}\n\n{r['case']}"},
             {'role': 'assistant', 'content': '{"decision": "%s", "reason": "%s"}' % (r['decision'], r['reason'])}],
            chat_template=template, tokenize=False,
            add_generation_prompt=False, enable_thinking=False)
        lens.append(len(tok(text, add_special_tokens=False)['input_ids']))
    max_len = max(lens)
    over = sum(1 for n in lens if n > int(cfg.get('max_length') or 1024))
    if verbose:
        print(f'preflight: {len(rows)} rows, max {max_len} tokens, '
              f'zero over 512: {sum(1 for n in lens if n > 512) == 0}, '
              f'over max_length: {over}')
    if over:
        print(f'FIT-FAIL: {over} rows exceed max_length {cfg.get("max_length")}')
        return 2
    return 0


def adapter_check(model, cfg, verbose=True):
    targets = cfg.get('lora_target_modules') or []
    adapted = []
    for name, module in model.named_modules():
        if any(name.endswith('.' + t) or name == t or name.endswith(t) for t in targets):
            if hasattr(module, 'weight') and isinstance(module.weight, torch.Tensor):
                adapted.append(name)
    mtp_hits = [n for n in adapted if 'mtp' in n]
    vision_hits = [n for n in adapted if 'vision' in n or 'visual' in n]
    attn = [n for n in adapted if n.endswith(('q_proj', 'k_proj', 'v_proj', 'o_proj'))]
    mixer = [n for n in adapted if n.endswith(('in_proj', 'out_proj'))]
    if verbose:
        print(f'adapter: {len(adapted)} modules '
              f'({len(attn)} attention, {len(mixer)} Mamba mixer)')
    if not adapted:
        print('FIT-FAIL: no adapter targets matched')
        return 2
    if mtp_hits:
        print(f'FIT-FAIL: adapter targets MTP head: {mtp_hits[:5]}')
        return 2
    if vision_hits:
        print(f'FIT-FAIL: adapter targets vision modules: {vision_hits[:5]}')
        return 2
    if not attn:
        print('FIT-FAIL: no attention modules adapted')
        return 2
    if not mixer:
        print('FIT-FAIL: no Mamba mixer modules adapted')
        return 2
    return 0


def main():
    args = parse_args()
    cfg = load_config(args.config)
    root = args.root
    print('== fit test: Nemotron Chancellor judge ==')
    print(f'  model: {cfg["model_name_or_path"]}@{cfg.get("model_revision")}')
    print(f'  micro-batch {cfg.get("per_device_train_batch_size")} x '
          f'accum {cfg.get("gradient_accumulation_steps")}, '
          f'grad checkpointing {cfg.get("gradient_checkpointing")}')
    if not args.no_preflight:
        rc = preflight(cfg, root)
        if rc:
            return rc
        if args.preflight_only:
            print('preflight OK')
            return 0
    if not torch.cuda.is_available():
        print('FIT-FAIL: no CUDA device')
        return 2
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        model_path = root / 'checkpoints' / 'chancellor-judge-nemotron-base'
        load_path = model_path if model_path.exists() else cfg['model_name_or_path']
        model = AutoModelForCausalLM.from_pretrained(
            load_path, revision=cfg.get('model_revision'),
            dtype=torch.bfloat16, trust_remote_code=False,
            local_files_only=not isinstance(load_path, str))
    except Exception as e:  # noqa: BLE001 — loader failure is a test failure (1)
        print(f'TEST-FAIL: base load failed: {e}')
        return 1
    rc = adapter_check(model, cfg)
    if rc:
        return rc
    # Load the tokenizer and render the first row, so a template or
    # tokeniser failure is caught here, not in the epoch.
    try:
        tok = AutoTokenizer.from_pretrained(
            cfg['model_name_or_path'], revision=cfg.get('model_revision'),
            local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = cfg.get('pad_token', '<unk>')
        template = (root / cfg['chat_template']).read_text()
        rows = load(root / 'projects/chancellor-nemotron/data/train.jsonl')
        text = tok.apply_chat_template(
            [{'role': 'user', 'content': f"{PROMPT}\n\n{rows[0]['case']}"},
             {'role': 'assistant', 'content': '{"decision": "%s", "reason": "%s"}' % (rows[0]['decision'], rows[0]['reason'])}],
            chat_template=template, tokenize=False,
            add_generation_prompt=False, enable_thinking=False)
        print(f'  template render OK ({len(text)} chars, first row)')
    except Exception as e:  # noqa: BLE001 — template/tokenizer failure is a test failure (1)
        print(f'TEST-FAIL: template/tokenizer: {e}')
        return 1
    # Fit probe: a few real steps at the configured micro-batch.
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, default_data_collator
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_epoch import preprocess  # noqa: E402
    try:
        peft_cfg = LoraConfig(
            r=int(cfg.get('lora_r') or 64), lora_alpha=int(cfg.get('lora_alpha') or 128),
            target_modules=cfg.get('lora_target_modules') or [],
            lora_dropout=0.0, task_type='CAUSAL_LM')
        model = get_peft_model(model, peft_cfg)
        model.to('cuda')
        train_rows = preprocess(tok, rows[:args.steps * 2], template,
                                int(cfg.get('max_length') or 1024))
        trainer = Trainer(
            model=model, args=TrainingArguments(
                output_dir='checkpoints/chancellor-nemotron-fit-test',
                per_device_train_batch_size=int(cfg.get('per_device_train_batch_size') or 1),
                num_train_epochs=1, max_steps=args.steps,
                gradient_checkpointing=bool(cfg.get('gradient_checkpointing') or True),
                logging_steps=1, save_strategy='no', report_to='none',
                seed=int(cfg.get('seed') or 617)),
            train_dataset=train_rows,
            data_collator=default_data_collator)
        result = trainer.train()
    except torch.OutOfMemoryError:
        print('FIT-FAIL: out of GPU memory during the fit probe')
        return 2
    except Exception as e:  # noqa: BLE001 — a probe failure is a test failure (1)
        print(f'TEST-FAIL: fit probe failed: {e}')
        return 1
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    free = total - reserved
    print(f'  peak allocated: {peak:.2f} GiB, reserved {reserved:.2f} GiB, '
          f'free at peak: {free:.2f} GiB (device {total:.0f} GiB)')
    print(f'  loss: {result.training_loss}')
    if free < float(args.margin):
        print(f'FIT-FAIL: free at peak {free:.2f} GiB < margin {args.margin} GiB')
        return 2
    print(f'FITS — {peak:.2f} GiB allocated, {free:.2f} GiB free at peak '
          f'(margin {args.margin} GiB)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
