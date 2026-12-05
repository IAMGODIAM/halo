"""Reference offline Glimmer evaluation for paired base and adapter runs.

Requires the competition image (Torch, Transformers with Muse Glimmer, PEFT).
Loads previously staged checkpoints only, on a GPU; never calls an inference API.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', required=True, type=Path)
    p.add_argument('--adapter-dir', type=Path)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    for path in (a.model_dir, a.adapter_dir):
        if path is not None and not path.is_dir():
            p.error(f'No local checkpoint directory: {path}')
    import torch
    from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration, set_seed
    if not torch.cuda.is_available():
        p.error('Glimmer 30B requires suitable GPU hardware')
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
    template = (ROOT.parent.parent / 'jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja').read_text()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(a.model_dir, dtype=torch.bfloat16, local_files_only=True).to('cuda')
    if a.adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter_dir, local_files_only=True)
    model.eval()
    with a.out.open('x') as f, torch.inference_mode():
        for row in load(ROOT / 'data/eval.jsonl'):
            inputs = tok.apply_chat_template(
                [{'role': 'user', 'content': f"{PROMPT}\n\n{row['case']}"}],
                chat_template=template, add_generation_prompt=True,
                return_dict=True, return_tensors='pt', reasoning_effort='low').to('cuda')
            ids = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.2, top_p=0.95)
            generated = tok.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=False)
            if '<|start|>assistant to=user' in generated:
                generated = generated.rsplit('<|start|>assistant to=user', 1)[-1]
            if '<|message|>' in generated:
                generated = generated.split('<|message|>', 1)[-1]
            answer = generated.split('<|eot|>', 1)[0]
            f.write(json.dumps({'id': row['id'], **decode_verdict(answer)}) + '\n')


if __name__ == '__main__':
    main()
