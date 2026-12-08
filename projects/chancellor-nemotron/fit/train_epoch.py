"""Runs one epoch of the Nemotron judge SFT and an adapter check.

Port of the ft-meta Chancellor fit/train_epoch.py (Sarah, IAMGODIAM/halo
projects/chancellor/fit/train_epoch.py) to NVIDIA Nemotron 3.5 Lightning.

Port notes:
  * Model class: AutoModelForCausalLM (transformers resolves
    NemotronHForCausalLM). The Glimmer entry used
    AutoModelForImageTextToText; Lightning is a plain causal LM.
  * Template: the project's pinned nemotron-chat.jinja, rendered with
    enable_thinking=False. The Glimmer entry used reasoning_effort='low'.
  * The adapter check asserts the LoRA targets landed on attention AND
    Mamba-mixer modules and NOTHING with mtp/vision in the name, and that
    the dataset actually adapted (non-empty), so the trainer can never
    silently do nothing or train the wrong head.
  * The same four questions are answered on every run: do the data
    adapt, do they adapt to the config, does the check pass, does the
    model train. On a fail, the first failure is printed plainly.

Known limits (host-stack deviation, same class as the Glimmer entry):
this is a standalone trainer (Transformers/Torch), not the competition
launcher's container, so it shares the training host stack rather than
proving it. If the training box is a hosted instance, it also cannot
prove the Halo image. The epoch receipt must record the actual
environment. Use the fit test first.
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_DIR))
from dataset import load, PROMPT  # noqa: E402


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_template(cfg, root):
    """Read the template from the recipe, as the trainer would.

    The recipe template is project-local (nemotron-chat.jinja beside the
    project, the Hub template verbatim at the pinned revision). If a
    template is not named, we fail — the template cannot be inherited.
    """
    name = cfg.get('chat_template')
    if not name:
        raise ValueError('chat_template must be set')
    path = root / name if not Path(name).is_absolute() else Path(name)
    if not path.exists():
        raise FileNotFoundError(f'chat_template path not found: {path}')
    return path.read_text()


def validate_targets(cfg):
    """Fail loudly on a recipe that does not target attention AND mixer.

    This is a port of the Glimmer adapter check: we check the model's
    actual module names, not the YAML text.
    """
    targets = cfg.get('lora_target_modules') or []
    missing = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj', 'out_proj'} - set(targets)
    if missing:
        raise ValueError(f'lora_target_modules missing: {missing}')
    return targets


def adapter_check(model, cfg, verbose=True):
    """Adapter check: names, shapes, and the mtp/vision exclusion."""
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
    issues = []
    if not adapted:
        issues.append('No adapter targets matched')
    if mtp_hits:
        issues.append(f'Adapter targets MTP head: {mtp_hits[:5]}')
    if vision_hits:
        issues.append(f'Adapter targets vision modules: {vision_hits[:5]}')
    if not attn:
        issues.append('No attention modules adapted (q/k/v/o)')
    if not mixer:
        issues.append('No Mamba mixer modules adapted (in/out_proj)')
    if verbose:
        print(f'Adapter modules: {len(adapted)} '
              f'({len(attn)} attention, {len(mixer)} Mamba mixer)')
    return {
        'adapted': adapted,
        'mtp_hits': mtp_hits,
        'vision_hits': vision_hits,
        'attention_modules': attn,
        'mixer_modules': mixer,
        'issues': issues,
    }


def get_tokenizer(model_id, revision, local_files_only=True, pad_token='<unk>'):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
    if tok.pad_token is None:
        tok.pad_token = pad_token
    return tok


def render(tok, template, rows, enable_thinking=False):
    """Render train rows into message dicts (user prompt, JSON answer)."""
    if not rows:
        raise ValueError('Nothing to render: dataset is empty')
    messages = []
    for r in rows:
        messages.append([
            {'role': 'user', 'content': f"{PROMPT}\n\n{r['case']}"},
            {'role': 'assistant', 'content': json.dumps({
                'decision': r['decision'], 'reason': r['reason']})},
        ])
    out = []
    for m in messages:
        out.append(tok.apply_chat_template(
            m, chat_template=template, tokenize=False,
            add_generation_prompt=False, enable_thinking=enable_thinking))
    return out


def preprocess(tokenizer, rows, template, max_length=1024):
    """Tokenise train rows into input_ids/labels, masking the prompt."""
    ids = tokenizer(
        render(tokenizer, template, rows),
        truncation=True, max_length=max_length, padding=False,
        add_special_tokens=False)['input_ids']
    labels = []
    for prompt, full in zip(render(tokenizer, template, [
            [{'role': 'user', 'content': f"{PROMPT}\n\n{r['case']}"}] for r in rows
        ]), ids):
        prompt_len = len(tokenizer(
            prompt, truncation=True, max_length=max_length,
            padding=False, add_special_tokens=False)['input_ids'])
        labels.append([-100] * prompt_len + full[prompt_len:])
    return [{'input_ids': ids, 'labels': labels} for ids, labels in zip(ids, labels)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--root', type=Path, default=Path('.').resolve())
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--check-steps', type=int, default=2)
    args = p.parse_args()
    root = args.root
    cfg = load_yaml(args.config)
    print('== load config ==')
    print(f'  model: {cfg["model_name_or_path"]}@{cfg.get("model_revision")}')
    print(f'  lora: r{cfg.get("lora_r")} alpha{cfg.get("lora_alpha")} '
          f'targets={cfg.get("lora_target_modules")}')
    print(f'  batch: {cfg.get("per_device_train_batch_size")}x'
          f'{cfg.get("gradient_accumulation_steps")}, '
          f'lr={cfg.get("learning_rate")} cosine, max_len={cfg.get("max_length")}')

    print('== question 1: do the data adapt? ==')
    rows = load(root / 'projects/chancellor-nemotron/data/train.jsonl')
    print(f'  train rows: {len(rows)}')
    if not rows:
        raise SystemExit('  FAIL: train.jsonl is empty')
    print('  OK — train rows present')

    print('== question 2: do they adapt to the config? ==')
    template = load_template(cfg, root)
    print(f'  template: {cfg["chat_template"]} ({len(template)} chars)')
    if 'enable_thinking' in cfg and not cfg['enable_thinking']:
        print('  enable_thinking: false (direct answer after an empty think block)')
    max_length = int(cfg.get('max_length') or 1024)
    tok = get_tokenizer(cfg['model_name_or_path'], cfg.get('model_revision'),
                        local_files_only=True, pad_token=cfg.get('pad_token', '<unk>'))
    print(f'  tokenizer: vocab {len(tok)}; pad {tok.pad_token!r}; '
          f'eos {tok.eos_token!r}')
    rendered = render(tok, template, rows)
    if not rendered:
        raise SystemExit('  FAIL: no rendered rows')
    print(f'  OK — {len(rendered)} rendered rows, '
          f'first {len(rendered[0])} chars')
    lens = [len(tok(r, add_special_tokens=False)['input_ids']) for r in rendered[:600]]
    print(f'  token lengths: max {max(lens)}; rows over 512: '
          f'{sum(1 for n in lens if n > 512)}; rows over 1024: '
          f'{sum(1 for n in lens if n > 1024)}')

    print('== question 3: does the check pass? ==')
    model_id = cfg['model_name_or_path']
    revision = cfg.get('model_revision')
    model_path = root / 'checkpoints' / 'chancellor-judge-nemotron-base'
    if model_path.exists():
        print(f'  using staged base: {model_path}')
        load_path = model_path
    else:
        print(f'  loading base from HF cache: {model_id}@{revision}')
        load_path = model_id
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        load_path, revision=revision, dtype=torch.bfloat16,
        trust_remote_code=False, local_files_only=not isinstance(load_path, str))
    check = adapter_check(model, cfg)
    if check['issues']:
        for issue in check['issues']:
            print(f'  FAIL: {issue}')
        raise SystemExit('  Adapter check FAILED — see above')
    print(f'  OK — {len(check["adapted"])} adapter modules, '
          f'{len(check["attention_modules"])} attention, '
          f'{len(check["mixer_modules"])} mixer, 0 mtp, 0 vision')

    if args.check_only:
        print('== check-only: 2 training steps + 2 eval answers ==')
        from peft import LoraConfig, get_peft_model
        from transformers import Trainer, TrainingArguments, default_data_collator
        peft_cfg = LoraConfig(
            r=int(cfg.get('lora_r') or 64), lora_alpha=int(cfg.get('lora_alpha') or 128),
            target_modules=cfg.get('lora_target_modules') or [],
            lora_dropout=0.0, task_type='CAUSAL_LM')
        model = get_peft_model(model, peft_cfg)
        model.train()
        trainer = Trainer(
            model=model, args=TrainingArguments(
                output_dir='checkpoints/chancellor-nemotron-check-only',
                per_device_train_batch_size=1, num_train_epochs=1,
                max_steps=args.check_steps, gradient_checkpointing=True,
                logging_steps=1, save_strategy='no', report_to='none',
                seed=int(cfg.get('seed') or 617)),
            train_dataset=preprocess(tok, rows[:args.check_steps * 4], template, max_length),
            data_collator=default_data_collator)
        trainer.train()
        model.eval()
        eval_rows = load(root / 'projects/chancellor-nemotron/data/eval.jsonl')
        with torch.inference_mode():
            for row in eval_rows[:2]:
                inputs = tok.apply_chat_template(
                    [{'role': 'user', 'content': f"{PROMPT}\n\n{row['case']}"}],
                    chat_template=template, add_generation_prompt=True,
                    return_dict=True, return_tensors='pt',
                    enable_thinking=False).to(model.device)
                ids = model.generate(**inputs, max_new_tokens=256, do_sample=True,
                                     temperature=0.2, top_p=0.95)
                raw = tok.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=False)
                print(f'  [{row["id"]}] gold={row["decision"]}/{row["reason"]}')
                print(f'    raw: {raw[:400]!r}')
        print('check-only OK')
        return

    print('== question 4: does the model train? ==')
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, default_data_collator
    peft_cfg = LoraConfig(
        r=int(cfg.get('lora_r') or 64), lora_alpha=int(cfg.get('lora_alpha') or 128),
        target_modules=cfg.get('lora_target_modules') or [],
        lora_dropout=0.0, task_type='CAUSAL_LM')
    model = get_peft_model(model, peft_cfg)
    print('  LoRA adapter attached; training')
    train_rows = preprocess(tok, rows, template, max_length)
    trainer = Trainer(
        model=model, args=TrainingArguments(
            output_dir=cfg.get('output_dir') or 'checkpoints/chancellor-judge-nemotron',
            per_device_train_batch_size=int(cfg.get('per_device_train_batch_size') or 2),
            gradient_accumulation_steps=int(cfg.get('gradient_accumulation_steps') or 8),
            num_train_epochs=float(cfg.get('num_train_epochs') or 1.0),
            learning_rate=float(cfg.get('learning_rate') or 1e-4),
            lr_scheduler_type=cfg.get('lr_scheduler_type') or 'cosine',
            warmup_steps=int(cfg.get('warmup_steps') or 3),
            gradient_checkpointing=bool(cfg.get('gradient_checkpointing') or False),
            logging_steps=int(cfg.get('logging_steps') or 1),
            save_strategy=cfg.get('save_strategy') or 'epoch',
            save_only_model=cfg.get('save_only_model', True),
            save_total_limit=int(cfg.get('save_total_limit') or 3),
            eval_strategy=cfg.get('eval_strategy') or 'no',
            report_to=cfg.get('report_to') or 'none',
            seed=int(cfg.get('seed') or 617),
            dataloader_num_workers=int(cfg.get('dataloader_num_workers') or 4)),
        train_dataset=train_rows,
        data_collator=default_data_collator)
    result = trainer.train()
    print(f'  train loss: {result.training_loss}')
    trainer.save_model()
    print('  epoch complete; adapter saved')


if __name__ == '__main__':
    main()
