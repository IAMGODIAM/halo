"""Lean judge path for the opt-nemotron entry (CPU-testable without the model).

Reuses the ft-nemotron port's loader and strict verdict parser
(decode_verdict, strip_think, channel_of — unchanged, same output
shape, same seeds), adapted for the compressed prompt:

* ``--compressed`` renders the compressed prompt (prompt_compress)
  instead of the full prompt, for both the GPU eval path and the
  CPU render path.
* ``--render-only`` writes the rendered prompts (through the pinned
  nemotron-chat.jinja, thinking off) to a JSONL file WITHOUT loading
  any model — this is the CPU-testable path: it proves the compressed
  rows render, the template accepts them, and the verdict parser
  handles the expected outputs, with no GPU and no weights.

The GPU path is the port's paired base/adapter run, unchanged except
that it honours --compressed. It requires a GPU and staged
checkpoints, loads previously staged checkpoints only, and never
calls an inference API.
"""
import argparse
import json
from pathlib import Path

from bench import load
from dataset import ROOT, PROMPT
from prompt_compress import compress_eval_prompt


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


def strip_think(text):
    """Drop a leading <think>...</think> block if the model emitted one."""
    if '<think>' in text and '</think>' in text:
        return text.split('</think>', 1)[-1]
    return text


def channel_of(generated):
    stripped = generated.lstrip()
    if stripped.startswith('{'):
        return 'json'
    if '<think>' in generated:
        return 'think'
    return 'other'


def render_prompt(case, template, compressed=False):
    """Render one eval case through the pinned template, thinking off."""
    content = compress_eval_prompt(case) if compressed else f'{PROMPT}\n\n{case}'
    return template.render(messages=[{'role': 'user', 'content': content}],
                           add_generation_prompt=True, enable_thinking=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--adapter-dir', type=Path)
    p.add_argument('--seed', type=int, default=617)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--compressed', action='store_true',
                   help='judge with the compressed prompt (opt arm)')
    p.add_argument('--render-only', action='store_true',
                   help='CPU path: write rendered prompts only, load no model')
    p.add_argument('--eval-file', type=Path, default=ROOT / 'data/eval.jsonl',
                   help='Eval file to score (default: data/eval.jsonl; '
                        'the independent holdout is scored by passing its file here)')
    a = p.parse_args()
    import jinja2
    template = jinja2.Environment().from_string((ROOT / 'nemotron-chat.jinja').read_text())
    rows = load(a.eval_file)
    if a.render_only:
        with a.out.open('w') as f:
            for row in rows:
                f.write(json.dumps({'id': row['id'],
                                    'prompt': render_prompt(row['case'], template, a.compressed)}) + '\n')
        print(f'rendered {len(rows)} prompts ({ "compressed" if a.compressed else "full" }) to {a.out}')
        return 0
    if a.model_dir is None:
        p.error('--model-dir is required unless --render-only is given')
    for path in (a.model_dir, a.adapter_dir):
        if path is not None and not path.is_dir():
            p.error(f'No local checkpoint directory: {path}')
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
        p.error('Nemotron 30B requires suitable GPU hardware')
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = '<unk>'
    model = AutoModelForCausalLM.from_pretrained(
        a.model_dir, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False).to('cuda')
    if a.adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter_dir, local_files_only=True)
    model.eval()
    raw_path = a.out.with_suffix('.raw.jsonl')
    with a.out.open('x') as f, raw_path.open('x') as rf, torch.inference_mode():
        for row in rows:
            content = compress_eval_prompt(row['case']) if a.compressed else f"{PROMPT}\n\n{row['case']}"
            inputs = tok.apply_chat_template(
                [{'role': 'user', 'content': content}],
                chat_template=(ROOT / 'nemotron-chat.jinja').read_text(),
                add_generation_prompt=True,
                return_dict=True, return_tensors='pt',
                enable_thinking=False).to('cuda')
            ids = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.2, top_p=0.95)
            generated = tok.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=False)
            # Preserve the raw completion + how it opened, so a parse
            # failure can later be separated from a think-block wrap
            # or truncation.
            rf.write(json.dumps({'id': row['id'], 'channel': channel_of(generated), 'raw': generated}) + '\n')
            answer = strip_think(generated.split('<|im_end|>', 1)[0])
            f.write(json.dumps({'id': row['id'], **decode_verdict(answer)}) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
