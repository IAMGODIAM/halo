"""Reference offline Ministral evaluation for paired base and lean runs.

Port of the ft-nemotron Chancellor infer.py (IAMGODIAM/halo
projects/chancellor-nemotron/infer.py) to Mistral Ministral 3 8B
Instruct (mistralai/Ministral-3-8B-Instruct-2512).

Port notes (what changed and why):
  * Model class: AutoModelForCausalLM (Ministral is a plain dense
    causal LM). The Nemotron port used the same class; the change
    here is the model, the template, and the prompt handling.
  * Template: the project's pinned ministral-chat.jinja, rendered
    with ministral_render.py (strftime_now pinned to 2026-12-08).
    Unlike the Nemotron template, the Ministral template has no
    add_generation_prompt block and no think handling: a user-last
    render ends with '[/INST]' and the model generates from there.
  * System prompt: the lean recipe trains with the minimal judge
    system line (see prompt_compress / ministral_render), so the
    default here is --system minimal. --system default renders with
    the pinned repo system prompt instead, for the base comparison.
    The two must never be mixed between training and eval.
  * Prompt: --compress renders the eval prompts through
    prompt_compress (the optimization under test); without it the
    full prompts are used. Same flag discipline as the system flag:
    the eval rendering must match the training rendering.
  * Channel: Ministral emits no think blocks, so the completion is
    split on '</s>' and the channel is json / other only.
  * Sampling, seeds, output shape, and the strict verdict parser are
    unchanged from the Nemotron port, so the paired numbers compare
    on the same 15 eval cases with the same harness.

Requires a GPU for the model run; loads previously staged
checkpoints only, on the GPU; never calls an inference API.
--dry-run renders prompts (and counts tokens when the tokenizer is
available) without loading the model, so the render path is
CPU-testable.
"""
import argparse
import json
from pathlib import Path

from bench import load
from dataset import ROOT, PROMPT
from ministral_render import MINIMAL_SYSTEM_PROMPT, pinned_system_prompt, render
from prompt_compress import compress_user_content


def decode_verdict(answer):
    # Reject prose, trailing JSON and duplicate keys rather than fishing for a valid block.
    def unique_keys(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError('Duplicate response key')
        return value
    try:
        parsed = json.loads(answer.strip(), object_pairs_hook=unique_keys)
    except ValueError:
        return {}
    if type(parsed) is not dict or set(parsed) != {'decision', 'reason'}:
        return {}
    return parsed if all(type(v) is str for v in parsed.values()) else {}


def channel_of(generated):
    return 'json' if generated.lstrip().startswith('{') else 'other'


def build_messages(case, *, system, compress):
    content = f"{PROMPT}\n\n{case}"
    if compress:
        content, _ = compress_user_content(content)
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': content}]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--adapter-dir', type=Path)
    p.add_argument('--seed', type=int, default=617)
    p.add_argument('--out', type=Path)
    p.add_argument('--eval-file', type=Path, default=ROOT / 'data/eval.jsonl',
                   help='Eval file to score (default: data/eval.jsonl; '
                        'the independent holdout is scored by passing its file here)')
    p.add_argument('--system', choices=('minimal', 'default'), default='minimal',
                   help='System prompt rendering (default: minimal, the lean recipe)')
    p.add_argument('--compress', action='store_true',
                   help='Render eval prompts through prompt_compress (the lean recipe)')
    p.add_argument('--dry-run', action='store_true',
                   help='Render prompts only; do not load the model (CPU-testable)')
    p.add_argument('--dry-run-rows', type=int, default=3)
    p.add_argument('--tokenizer', type=Path, default=None,
                   help='tokenizer.json for token counts in --dry-run')
    a = p.parse_args()
    system = (MINIMAL_SYSTEM_PROMPT if a.system == 'minimal'
              else pinned_system_prompt())
    if a.dry_run:
        rows = load(a.eval_file)[:a.dry_run_rows]
        tok = None
        if a.tokenizer is not None:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(a.tokenizer))
        for row in rows:
            text = render(build_messages(row['case'], system=system,
                                         compress=a.compress),
                          add_generation_prompt=True)
            line = f"{row['id']}: {len(text)} chars"
            if tok is not None:
                line += f", {len(tok.encode(text).ids)} tokens"
            print(line)
        return 0
    for path in (a.model_dir, a.adapter_dir):
        if path is not None and not path.is_dir():
            p.error(f'No local checkpoint directory: {path}')
    if a.out is None:
        p.error('--out is required for a model run')
    if a.adapter_dir is not None:
        # Fail fast on an incomplete adapter BEFORE paying for the base load
        # (Wabi second-seat, 2026-12-06, carried over from the Glimmer entry).
        names = {q.name for q in a.adapter_dir.iterdir()}
        if 'adapter_config.json' not in names or not (
                {'adapter_model.safetensors', 'adapter_model.bin'} & names):
            p.error(f'Adapter directory lacks config/weights: {a.adapter_dir}')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    if not torch.cuda.is_available():
        p.error('Ministral 8B requires suitable GPU hardware')
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = '<pad>'
    model = AutoModelForCausalLM.from_pretrained(
        a.model_dir, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False).to('cuda')
    if a.adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter_dir, local_files_only=True)
    model.eval()
    raw_path = a.out.with_suffix('.raw.jsonl')
    with a.out.open('x') as f, raw_path.open('x') as rf, torch.inference_mode():
        for row in load(a.eval_file):
            inputs = tok(render(build_messages(row['case'], system=system,
                                              compress=a.compress),
                                add_generation_prompt=True),
                         return_tensors='pt').to('cuda')
            ids = model.generate(**inputs, max_new_tokens=256, do_sample=True,
                                 temperature=0.2, top_p=0.95)
            generated = tok.decode(ids[0, inputs['input_ids'].shape[1]:],
                                   skip_special_tokens=False)
            # Preserve the raw completion + how it opened, so a parse
            # failure can later be separated from truncation.
            rf.write(json.dumps({'id': row['id'], 'channel': channel_of(generated),
                                 'raw': generated}) + '\n')
            answer = generated.split('</s>', 1)[0]
            f.write(json.dumps({'id': row['id'], **decode_verdict(answer)}) + '\n')


if __name__ == '__main__':
    main()
