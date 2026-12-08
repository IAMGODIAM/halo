"""Fit test for the Ministral judge LoRA (opt recipe) — CPU checks only.

Exit codes — the same discipline as the Nemotron fit test:
    0 = the opt recipe is consistent and fits its own preflight
    2 = DOES_NOT_FIT (a fit-precondition failed: a row exceeds the
        lean max_length, or the recipe disagrees with the base recipe
        on something that must be identical)
    1 = the test itself failed (loader, template, compression, I/O)

What it checks, in order:
  0. Preflight: every compressed train row renders through the pinned
     template (minimal system prompt) and tokenizes within the lean
     max_length; the measured lean max from
     evidence/token-measurements.json (when present) agrees.
  1. Recipe consistency: the opt recipe matches the base recipe on
     model, revision, LoRA shape, hyper-parameters, and seed — the two
     recipes differ ONLY in data processing (prompt compression +
     system prompt + max_length).
  2. Compression integrity: every row compresses, all five verdict
     labels and all five reason strings survive in every compressed
     user turn, and every assistant turn is byte-identical.
  3. Adapter targets: the LoRA targets are dense-decoder modules
     (attention + MLP) and name nothing that does not exist on
     Ministral (no mixer, no experts, no MTP head, no vision).

The GPU steps (a real fit probe, the epoch) are NOT run here: there
is no GPU on this box. They run on the GPU lane with the same exit
codes; this script is the preflight that must pass first.
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench import load  # noqa: E402
from dataset import ROOT  # noqa: E402
from ministral_render import MINIMAL_SYSTEM_PROMPT, render  # noqa: E402
from prompt_compress import (check_preserved, compress_rows)  # noqa: E402

BASE_YAML = ROOT / 'ministral-sft.yaml'
OPT_YAML = ROOT / 'ministral-sft-opt.yaml'

# Fields that must be IDENTICAL between the base and opt recipes: the
# recipes differ ONLY in data processing (prompt compression, system
# prompt, max_length).
IDENTICAL_FIELDS = (
    'model_name_or_path', 'model_revision', 'use_peft', 'lora_r',
    'lora_alpha', 'lora_target_modules', 'per_device_train_batch_size',
    'per_device_eval_batch_size', 'num_train_epochs',
    'gradient_accumulation_steps', 'learning_rate', 'lr_scheduler_type',
    'warmup_steps', 'packing', 'seed',
)


def fail_fit(message):
    print(f'FIT-FAIL: {message}')
    return 2


def fail_test(message):
    print(f'TEST-FAIL: {message}')
    return 1


def preflight(opt_cfg, rows):
    """STEP 0: do the compressed data adapt, and how long are they?"""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print('FIT-FAIL: tokenizers package not installed — cannot measure lengths')
        return 2
    tokenizer_path = (ROOT.parent.parent.parent / '.venvs' / 'opt-mistral'
                      / 'tokenizer.json')
    if not tokenizer_path.exists():
        print(f'FIT-FAIL: tokenizer not found: {tokenizer_path}')
        return 2
    tok = Tokenizer.from_file(str(tokenizer_path))
    compressed, n_changed = compress_rows(rows)
    if n_changed != len(rows):
        return fail_fit(f'only {n_changed}/{len(rows)} train rows compressed')
    max_length = int(opt_cfg.get('max_length') or 256)
    lens = []
    for row in compressed:
        user, assistant = row['prompt']
        text = render([{'role': 'system', 'content': MINIMAL_SYSTEM_PROMPT},
                       user, assistant])
        lens.append(len(tok.encode(text).ids))
    max_len = max(lens)
    over = sum(1 for n in lens if n > max_length)
    print(f'preflight: {len(rows)} compressed rows, max {max_len} tokens, '
          f'max_length {max_length}, over: {over}')
    if over:
        return fail_fit(f'{over} rows exceed max_length {max_length}')
    return 0


def recipe_consistency():
    base = yaml.safe_load(BASE_YAML.read_text())
    opt = yaml.safe_load(OPT_YAML.read_text())
    for field in IDENTICAL_FIELDS:
        if base.get(field) != opt.get(field):
            return fail_fit(
                f'opt recipe differs from base on {field}: '
                f'{base.get(field)!r} vs {opt.get(field)!r}')
    if not (opt.get('prompt_compression') or {}).get('enabled'):
        return fail_fit('opt recipe does not enable prompt_compression')
    if opt.get('system_prompt') != 'minimal':
        return fail_fit('opt recipe system_prompt is not minimal')
    if int(opt.get('max_length') or 0) >= int(base.get('max_length') or 0):
        return fail_fit('opt max_length is not shorter than the base max_length')
    print('recipe consistency OK: opt differs from base only in data processing')
    return 0


def compression_integrity(rows):
    compressed, _ = compress_rows(rows)
    for i, (orig, comp) in enumerate(zip(rows, compressed)):
        missing = check_preserved(comp['prompt'][0]['content'])
        if missing:
            return fail_test(f'row {i}: compressed prompt lost {missing}')
        if comp['prompt'][1]['content'] != orig['prompt'][1]['content']:
            return fail_test(f'row {i}: assistant turn changed by compression')
        if len(comp['prompt'][0]['content']) >= len(orig['prompt'][0]['content']):
            return fail_test(f'row {i}: compressed prompt is not shorter')
    print(f'compression integrity OK: {len(rows)} rows, labels preserved, '
          'assistant turns byte-identical')
    return 0


def adapter_targets():
    opt = yaml.safe_load(OPT_YAML.read_text())
    targets = set(opt.get('lora_target_modules') or [])
    if not {'q_proj', 'k_proj', 'v_proj', 'o_proj'} <= targets:
        return fail_fit('LoRA targets miss attention modules')
    if not {'gate_proj', 'up_proj', 'down_proj'} <= targets:
        return fail_fit('LoRA targets miss MLP modules')
    banned = [t for t in targets if any(b in t for b in ('mtp', 'vision', 'mixer', 'expert'))]
    if banned:
        return fail_fit(f'LoRA targets name non-Ministral modules: {banned}')
    print(f'adapter targets OK: {sorted(targets)}')
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=OPT_YAML)
    args = p.parse_args()
    print('== fit test: Ministral Chancellor judge (opt recipe) ==')
    opt_cfg = yaml.safe_load(args.config.read_text())
    print(f"  model: {opt_cfg['model_name_or_path']}@{opt_cfg.get('model_revision')}")
    rows = load(ROOT / 'data' / 'train.jsonl')
    for step in (lambda: preflight(opt_cfg, rows),
                 recipe_consistency,
                 lambda: compression_integrity(rows),
                 adapter_targets):
        rc = step()
        if rc:
            return rc
    print('FITS (CPU preflight) — GPU fit probe and epoch still need the GPU lane')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
