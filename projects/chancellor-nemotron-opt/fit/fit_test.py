"""CPU preflight for the opt-nemotron lean recipe (no GPU, no network).

Validates the opt recipe end-to-end on CPU. This is the preflight
half of the port's fit test (its STEP 0); the GPU memory fit half
(6 steps at micro-batch 1 on an H100) still needs the GPU lane and
is NOT claimed here.

Checks, in order:
  1. The lean recipe (nemotron-sft-opt.yaml) parses, pins the same
     base model + revision as the port, targets attention + Mamba
     mixer only, and names the compressed dataset.
  2. The compressed data exist and are faithful: same row count as
     the full files, same assistant answers (the SFT targets),
     same verdict labels; every compressed user prompt is strictly
     shorter and still carries all five verdict labels.
  3. The measured compressed max seq len (evidence/token-measurements.json)
     fits inside the recipe's max_length. If the measurements file is
     absent, the preflight fails with a clear message: run
     measure_tokens.py first.
  4. The pinned template renders a compressed train row (thinking off).

Exit codes (the port's discipline):
  0 = OPT RECIPE VALID (CPU preflight passed)
  2 = DOES_NOT_FIT (a fit precondition failed: bad recipe, unfaithful
      data, or compressed max exceeds max_length)
  1 = the test itself failed

Usage:
    python fit/fit_test.py [--root <project dir>]
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import ROOT, PROMPT  # noqa: E402
from prompt_compress import COMPRESSED_PROMPT, VERDICTS, REASONS, check_labels  # noqa: E402

MODEL_ID = 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'
MODEL_REVISION = 'a9904d24bcc1d289a1950fa9d2b978c47cf903b9'


def fail(msg):
    print(f'DOES_NOT_FIT: {msg}', file=sys.stderr)
    return 2


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--root', type=Path, default=ROOT)
    args = cli.parse_args()
    root = args.root

    # 1. Recipe.
    recipe_path = root / 'nemotron-sft-opt.yaml'
    try:
        recipe = yaml.safe_load(recipe_path.read_text())
    except Exception as exc:  # noqa: BLE001 - report, don't crash
        return fail(f'lean recipe does not parse: {exc}')
    if recipe.get('model_name_or_path') != MODEL_ID:
        return fail('lean recipe names the wrong base model')
    if recipe.get('model_revision') != MODEL_REVISION:
        return fail('lean recipe pins the wrong revision')
    targets = set(recipe.get('lora_target_modules') or [])
    if not {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj', 'out_proj'} <= targets:
        return fail('lean recipe LoRA targets are not attention + Mamba mixer')
    if any('mtp' in t or 'vision' in t for t in targets):
        return fail('lean recipe LoRA targets include mtp/vision')
    dataset = recipe.get('dataset') or []
    if not any('train-compressed.jsonl' in str(d) for d in dataset):
        return fail('lean recipe does not name the compressed dataset')
    max_length = recipe.get('max_length')
    if not isinstance(max_length, int) or max_length <= 0:
        return fail('lean recipe max_length is not a positive integer')
    if recipe.get('output_dir', '').endswith('chancellor-nemotron'):
        return fail('lean recipe output_dir collides with the ft-nemotron adapter')

    # 2. Compressed data are faithful.
    def load(name):
        return [json.loads(l) for l in (root / 'data' / name).read_text().splitlines() if l.strip()]
    for full_name, comp_name in (('train.jsonl', 'train-compressed.jsonl'),
                                 ('dev.jsonl', 'dev-compressed.jsonl')):
        full_path, comp_path = root / 'data' / full_name, root / 'data' / comp_name
        if not comp_path.is_file():
            return fail(f'{comp_name} missing — run `python dataset.py --compressed`')
        full, comp = load(full_name), load(comp_name)
        if len(full) != len(comp):
            return fail(f'{comp_name}: {len(comp)} rows, expected {len(full)}')
        for i, (f_row, c_row) in enumerate(zip(full, comp)):
            if f_row['prompt'][1] != c_row['prompt'][1]:
                return fail(f'{comp_name} row {i}: assistant answer changed')
            f_user = f_row['prompt'][0]['content']
            c_user = c_row['prompt'][0]['content']
            if not len(c_user) < len(f_user):
                return fail(f'{comp_name} row {i}: compressed prompt is not shorter')
            if not c_user.startswith(COMPRESSED_PROMPT + '\n\n'):
                return fail(f'{comp_name} row {i}: compressed prompt prefix wrong')
    missing = check_labels()
    if missing:
        return fail(f'compressed prompt is missing labels: {missing}')
    if len(COMPRESSED_PROMPT) >= len(PROMPT):
        return fail('compressed prompt is not shorter than the full prompt')

    # 3. Measured max fits max_length.
    meas_path = root / 'evidence/token-measurements.json'
    if not meas_path.is_file():
        return fail('evidence/token-measurements.json missing — run measure_tokens.py first')
    meas = json.loads(meas_path.read_text())
    last = meas['runs'][-1]
    comp_max = last['splits']['train']['compressed']['max_tokens']
    full_max = last['splits']['train']['full']['max_tokens']
    if comp_max > max_length:
        return fail(f'compressed max {comp_max} exceeds recipe max_length {max_length}')
    if full_max <= comp_max:
        return fail('measured full max is not longer than compressed max')

    # 4. Template renders a compressed row.
    import jinja2
    template = jinja2.Environment().from_string((root / 'nemotron-chat.jinja').read_text())
    row = load('train-compressed.jsonl')[0]
    rendered = template.render(messages=row['prompt'], add_generation_prompt=False,
                               enable_thinking=False)
    if '<|im_start|>assistant' not in rendered or '<think></think>' not in rendered:
        return fail('template did not render the compressed row as expected')

    print(f'OPT RECIPE VALID: compressed max {comp_max} tokens fits max_length {max_length} '
          f'(full max {full_max}); 600 + 40 compressed rows faithful; '
          f'verdicts {sorted(VERDICTS)} and reasons {sorted(REASONS)} intact')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
