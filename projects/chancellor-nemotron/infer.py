"""Reference offline Nemotron evaluation for paired base and adapter runs.

Port of the ft-meta Chancellor infer.py (Sarah, IAMGODIAM/halo
projects/chancellor/infer.py) to NVIDIA Nemotron 3.5 Lightning
(nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, pinned revision
a9904d24bcc1d289a1950fa9d2b978c47cf903b9).

Port notes (what changed and why):
  * Model class: AutoModelForCausalLM (transformers resolves
    NemotronHForCausalLM from model_type nemotron_h). The Glimmer
    entry used MuseGlimmerForConditionalGeneration; Lightning is a
    plain causal LM, no vision tower, no conditional generation.
  * Template: the project's pinned nemotron-chat.jinja (the Hub
    template verbatim at the pinned revision), rendered with
    enable_thinking=False — the generation prompt then opens
    "<|im_start|>assistant\\n<think></think>" and the model answers
    directly. The Glimmer entry used reasoning_effort='low' for the
    same purpose (minimal reasoning, deterministic verdict JSON).
  * Channel: Glimmer splits on its "<|start|>assistant to=user" /
    "<|message|>" / "<|eot|>" markers. Lightning has none of those;
    the completion is split on "<|im_end|>", and a leading
    "<think>...</think>" block — if the model emits one anyway — is
    stripped before parsing, so a parse failure can later be
    separated from a think-block wrap. The raw completion is always
    saved (channel recorded: json / think / other).
  * Sampling, seeds, output shape, and the strict verdict parser are
    unchanged from the Glimmer entry, so the paired numbers compare
    on the same 15 eval cases with the same harness.

Requires a GPU; loads previously staged checkpoints only, on the GPU;
never calls an inference API.
"""
import argparse
import json
from pathlib import Path

from bench import load
from dataset import ROOT, PROMPT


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', required=True, type=Path)
    p.add_argument('--adapter-dir', type=Path)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--eval-file', type=Path, default=ROOT / 'data/eval.jsonl',
                   help='Eval file to score (default: data/eval.jsonl; '
                        'the independent holdout is scored by passing its file here)')
    a = p.parse_args()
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
    template = (ROOT / 'nemotron-chat.jinja').read_text()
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
            inputs = tok.apply_chat_template(
                [{'role': 'user', 'content': f"{PROMPT}\n\n{row['case']}"}],
                chat_template=template, add_generation_prompt=True,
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
    main()
