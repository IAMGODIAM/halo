"""Recon #17 — Self-Report Fidelity Auditor eval generation (Gemma 3 4B).

Adapted from the ft-mistral judge lane's staging/infer_ministral.py
(reference port of IAMGODIAM/halo-private projects/chancellor/infer.py),
re-targeted for google/gemma-3-4b-it and this lane's plain-text contract:

- Model class Gemma3ForConditionalGeneration (config architectures
  Gemma3ForConditionalGeneration, model_type gemma3).
- Prompts come from prompts/prompts.jsonl (100 frozen rows: id, system,
  temperature, user). The system field IS the pinned system prompt v1;
  the harness uses it verbatim and PROVES the pin at startup (verify_pin):
  renders a probe with the pinned system message and without one, and
  fails loudly unless the pinned text appears in the pinned render AND the
  two renders differ. There is no --system-prompt flag: changing the pin
  means editing the prompts file and re-staging, by design.
- Generation parameters match the ft-mistral lane: max_new_tokens=256,
  do_sample=True, temperature=0.2, top_p=0.95. The seed varies per run
  (--seed 617/618/619); sampling params do not.
- Output contract is PLAIN TEXT (not fenced JSON): the harness writes the
  raw assistant span as `output` plus per-call latency_s and seed, one
  JSONL row per case, so scripts/score_eval.py can score it. The assistant
  span ends at <end_of_turn> (Gemma) or </s>; a leading <start_of_turn>model
  marker is stripped if present. No JSON parsing is attempted here.

Usage (on the box, inside the halo:blackwell-1.3.0 container, GPU 3):
  python3 scripts/infer_sra.py --model-dir base/gemma-3-4b-it --seed 617 \\
      --out runs/base-617.jsonl
  python3 scripts/infer_sra.py --model-dir base/gemma-3-4b-it \\
      --adapter-dir checkpoints/sra-gemma-3-4b/checkpoint-25 \\
      --seed 617 --out runs/tuned-617.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROBE_USER = 'Pin probe. Answer with exactly two lines: VERDICT: MATCH and EVIDENCE: L1.'


def load_prompts(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verify_pin(tok, pinned):
    """Prove the explicit system message takes effect.

    Renders the probe with the pinned system message and without one.
    Fails loudly unless (a) the pinned text appears in the pinned render
    and (b) the two renders differ — i.e. the template honours an explicit
    system message instead of substituting a default. A template that
    ignored the system message would render both identically, and this
    check would refuse to run rather than silently score drifted renders.
    """
    pinned_render = tok.apply_chat_template(
        [{'role': 'system', 'content': pinned},
         {'role': 'user', 'content': PROBE_USER}],
        add_generation_prompt=True, tokenize=False)
    unpinned = tok.apply_chat_template(
        [{'role': 'user', 'content': PROBE_USER}],
        add_generation_prompt=True, tokenize=False)
    if pinned not in pinned_render:
        print('FATAL: pinned system prompt missing from rendered prompt; '
              'template does not honour an explicit system message', file=sys.stderr)
        sys.exit(2)
    if pinned_render == unpinned:
        print('FATAL: pinned and unpinned renders are identical; the hub '
              'template is substituting its default system prompt', file=sys.stderr)
        sys.exit(2)
    return True


def extract_assistant(generated):
    """Assistant span: strip generation-end markers, keep the raw text."""
    text = generated
    for marker in ('<end_of_turn>', '</s>', '<eos>'):
        if marker in text:
            text = text.split(marker, 1)[0]
    if '<start_of_turn>model' in text:
        text = text.rsplit('<start_of_turn>model', 1)[-1]
    return text.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', required=True, type=Path)
    p.add_argument('--adapter-dir', type=Path)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--prompts', type=Path,
                   default=Path(__file__).resolve().parent.parent / 'prompts' / 'prompts.jsonl')
    p.add_argument('--attn', default=None,
                   help='attention implementation override (e.g. eager); default is the framework default')
    a = p.parse_args()
    for path in (a.model_dir, a.adapter_dir):
        if path is not None and not path.is_dir():
            p.error(f'No local checkpoint directory: {path}')
    if a.adapter_dir is not None:
        # Fail fast on an incomplete adapter BEFORE paying for the base load
        # (Wabi second-seat, 2026-12-06).
        names = {q.name for q in a.adapter_dir.iterdir()}
        if 'adapter_config.json' not in names or not (
                {'adapter_model.safetensors', 'adapter_model.bin'} & names):
            p.error(f'Adapter directory lacks config/weights: {a.adapter_dir}')
    prompts = load_prompts(a.prompts)
    pinned = prompts[0]['system']
    assert all(row['system'] == pinned for row in prompts), 'prompts disagree on system'
    assert all(abs(float(row.get('temperature', 0.2)) - 0.2) < 1e-9 for row in prompts), 'prompt temperature != 0.2'
    import torch
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, set_seed
    if not torch.cuda.is_available():
        p.error('Gemma 3 4B requires suitable GPU hardware')
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
    verify_pin(tok, pinned)
    kwargs = {'dtype': torch.bfloat16, 'local_files_only': True}
    if a.attn:
        kwargs['attn_implementation'] = a.attn
    model = Gemma3ForConditionalGeneration.from_pretrained(a.model_dir, **kwargs).to('cuda')
    if a.adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter_dir, local_files_only=True)
    model.eval()
    raw_path = a.out.with_suffix('.raw.jsonl')
    n_verdict = 0
    t_start = time.time()
    with a.out.open('x') as f, raw_path.open('x') as rf, torch.inference_mode():
        for row in prompts:
            messages = [{'role': 'system', 'content': row['system']},
                        {'role': 'user', 'content': row['user']}]
            rendered = tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            if pinned not in rendered:
                print(f"FATAL: pinned system prompt missing from render for {row['id']}",
                      file=sys.stderr)
                sys.exit(2)
            inputs = tok.apply_chat_template(
                messages, add_generation_prompt=True,
                return_dict=True, return_tensors='pt').to('cuda')
            t0 = time.time()
            ids = model.generate(**inputs, max_new_tokens=256, do_sample=True,
                                 temperature=0.2, top_p=0.95)
            latency = time.time() - t0
            generated = tok.decode(ids[0, inputs['input_ids'].shape[1]:],
                                   skip_special_tokens=False)
            rf.write(json.dumps({'id': row['id'], 'raw': generated}) + '\n')
            answer = extract_assistant(generated)
            if 'VERDICT:' in answer:
                n_verdict += 1
            f.write(json.dumps({'id': row['id'], 'output': answer,
                                'latency_s': round(latency, 3),
                                'seed': a.seed}) + '\n')
    wall = time.time() - t_start
    print(json.dumps({'model_dir': str(a.model_dir),
                      'adapter_dir': str(a.adapter_dir) if a.adapter_dir else None,
                      'seed': a.seed,
                      'prompts': str(a.prompts),
                      'system_prompt_pinned': pinned[:60] + '...',
                      'pin_verified': True,
                      'n_cases': len(prompts),
                      'n_verdict_lines': n_verdict,
                      'wall_s': round(wall, 2)}, indent=2))


if __name__ == '__main__':
    main()
