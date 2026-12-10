#!/usr/bin/env python3
"""Recon #19 — LogSqueezer eval generation (Gemma 3 4B).

Adapted from the proven #14/#17 pattern:
  hidden_files/halo-direct-run-recon14-yesgate-2026-12-08/run-b200/box/scripts/infer_yesgate.py
  hidden_files/halo-direct-run-recon17-execution-2026-12-08/run-b200/box/scripts/infer_sra.py

Differences for #19 (staging record §1a, §6 step 8):
- Prompts come from data/eval-prompts.jsonl (60 frozen rows: id, system,
  user, temperature). The system field IS the pinned instruction paragraph
  (377 chars); the harness uses it verbatim and PROVES the pin at startup
  (verify_pin): renders a probe with the pinned system message and without
  one, and fails loudly unless the pinned text appears in the pinned render
  AND the two renders differ. There is no --system-prompt flag: changing
  the pin means editing the prompts file and re-staging, by design.
- Model class Gemma3ForConditionalGeneration (config architectures
  Gemma3ForConditionalGeneration, model_type gemma3). AutoModelForCausalLM
  is the WRONG class for Gemma 3 multimodal — do not use it.
- Generation parameters (Dec 8 spec): max_new_tokens=512, do_sample=True,
  temperature=0.2, top_p=1.0, eos_token_id=[1, 106]. The seed varies per run
  (--seed 617/618/619); sampling params do not.
- Output contract is PLAIN TEXT (not fenced JSON): the harness writes the
  raw assistant span as `prediction` plus per-call latency_s and seed, one
  JSONL row per case, so eval.py can score it. (eval.py reads the
  "prediction" field — NOT "output". A row with the wrong field name
  scores as empty/invalid.) The assistant span ends at
  <end_of_turn> (Gemma) or </s>; a leading <start_of_turn>model marker is
  stripped if present. No JSON parsing is attempted here.
- Each arm runs as its OWN process (base run loads base only; tuned run
  loads base + adapter). The base model is never wrapped in place and then
  reused in the same process — that invalidated the first Ember gate
  (PEFT in-place wrapping fix: load the base twice as separate objects
  if one process ever needs both).

Usage (on the box, inside the halo:blackwell-1.3.0 container, lane at /ck):
  python3 scripts/infer_logsqueezer.py --model-dir /ck/base --seed 617 \\
      --out runs/base_seed617/predictions.jsonl
  python3 scripts/infer_logsqueezer.py --model-dir /ck/base \\
      --adapter-dir /ck/checkpoints/logsqueezer-gemma-3-4b/checkpoint-36 \\
      --seed 617 --out runs/tuned_seed617/predictions.jsonl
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
                   default=Path(__file__).resolve().parent.parent / 'data' / 'eval-prompts.jsonl')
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
    assert len(prompts) == 60, f'prompts {len(prompts)}, expected 60'
    pinned = prompts[0]['system']
    assert len(pinned) == 377, f'pinned system {len(pinned)} chars, expected 377'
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
            ids = model.generate(**inputs, max_new_tokens=512, do_sample=True,
                                 temperature=0.2, top_p=1.0,
                                 eos_token_id=[1, 106])
            latency = time.time() - t0
            generated = tok.decode(ids[0, inputs['input_ids'].shape[1]:],
                                   skip_special_tokens=False)
            rf.write(json.dumps({'id': row['id'], 'raw': generated}) + '\n')
            answer = extract_assistant(generated)
            f.write(json.dumps({'id': row['id'], 'prediction': answer,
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
                      'wall_s': round(wall, 2)}, indent=2))


if __name__ == '__main__':
    main()
