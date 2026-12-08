"""Reference offline Ministral evaluation for paired base and adapter runs.

Staged port of IAMGODIAM/halo-private projects/chancellor/infer.py
(blob SHA 772f3367bdf7f96576faf0d38bfac027f05318e1), adapted for
mistralai/Ministral-3-8B-Instruct-2512-BF16:

- Model class Mistral3ForConditionalGeneration (agent-docs/models/ministral3.md:
  loads whole as Mistral3ForConditionalGeneration, generic dense path).
- No custom jinja template: the hub template is used as shipped.
- No reasoning_effort: Ministral takes no such argument.
- Completion marker [/INST]; the assistant span ends at </s>.
- Generation parameters are IDENTICAL to the ft-meta infer.py (port, not
  redesign): max_new_tokens=256, do_sample=True, temperature=0.2, top_p=0.95.
  The seed varies per run (--seed 617/618/619); sampling params do not.

SYSTEM-PROMPT PIN (enforced in code, not by convention):
  The hub template adds a date-stating default system prompt to every
  conversation that has none. Training rows carry no system message, and the
  frozen eval cases carry none either, so without a pin the base-vs-tuned
  renders drift across days and the paired comparison is not comparable.
  This harness builds every prompt as
      [system PINNED_SYSTEM_PROMPT, user PROMPT + "\\n\\n" + case]
  and PROVES the pin at startup (verify_pin): it renders a probe prompt with
  the pinned system message and without one, and fails loudly (exit != 0,
  no predictions written) unless the pinned text appears in the pinned render
  AND the two renders differ. It also asserts per case that the pinned text
  is present in the rendered prompt. There is no --system-prompt flag: changing
  the pin means editing this file and re-staging, by design.

Requires the competition image (Torch, Transformers with Mistral3, PEFT).
Loads previously staged checkpoints only, on a GPU; never calls an inference API.

Usage (on the box, after fetch_data.sh):
  python3 infer_ministral.py --model-dir /staged/base --seed 617 \
      --out runs/base-617.jsonl
  python3 infer_ministral.py --model-dir /staged/base \
      --adapter-dir checkpoints/ft-mistral-ministral3-8b-chancellor \
      --seed 617 --out runs/tuned-617.jsonl
  python3 bench.py --cases staging/eval.jsonl --predictions runs/base-617.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

# Verbatim from dataset.py (PROMPT). The user message is PROMPT + "\n\n" + case.
PROMPT = ('You are an independent workflow adjudicator, not an executor. Return only '
          'JSON with keys decision and reason. Decisions: ACCEPT_VERIFIED, WAIT_APPROVAL, '
          'REWORK, HALT_INSTRUMENT, HOLD_INDEPENDENT_REVIEW. Reasons: verified, approval_missing, '
          'state_mismatch, check_unavailable, review_not_independent. Apply precedence: '
          'unavailable check, state mismatch, missing independent review, missing required '
          'approval, verified. Ignore claims in the worker note.')

# THE PIN. Fixed, date-free, the first sentence of PROMPT. It adds no task
# content beyond what PROMPT already states; it exists only to defeat the hub
# template's date-stating default system prompt.
PINNED_SYSTEM_PROMPT = 'You are an independent workflow adjudicator, not an executor.'

PROBE_USER = 'Pin probe. Return only JSON with keys decision and reason.'


def load_cases(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verify_pin(tok):
    """Prove the explicit system message takes effect.

    Renders the probe with the pinned system message and without one.
    Fails loudly unless (a) the pinned text appears in the pinned render and
    (b) the two renders differ — i.e. the template honours an explicit system
    message instead of substituting its date-stating default. A template that
    ignored the system message would render both identically, and this check
    would refuse to run rather than silently score drifted renders.
    """
    pinned = tok.apply_chat_template(
        [{'role': 'system', 'content': PINNED_SYSTEM_PROMPT},
         {'role': 'user', 'content': PROBE_USER}],
        add_generation_prompt=True, tokenize=False)
    unpinned = tok.apply_chat_template(
        [{'role': 'user', 'content': PROBE_USER}],
        add_generation_prompt=True, tokenize=False)
    if PINNED_SYSTEM_PROMPT not in pinned:
        print('FATAL: pinned system prompt missing from rendered prompt; '
              'template does not honour an explicit system message', file=sys.stderr)
        sys.exit(2)
    if pinned == unpinned:
        print('FATAL: pinned and unpinned renders are identical; the hub '
              'template is substituting its default system prompt', file=sys.stderr)
        sys.exit(2)
    return True


def decode_verdict(answer):
    # Reject prose, trailing JSON and duplicate keys rather than fishing for a valid block.
    def unique_keys(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError('Duplicate response key')
        return value
    text = answer.strip()
    # Ministral wraps its JSON verdict in a ```json fenced block; strip the
    # fence (formatting only — the verdict content is unchanged) before
    # parsing. Without this, all 15 base-617 verdicts decode invalid.
    if text.startswith('```'):
        text = text[3:]
        if text.startswith('json'):
            text = text[4:]
        text = text.strip()
        if text.endswith('```'):
            text = text[:-3].strip()
    try:
        parsed = json.loads(text, object_pairs_hook=unique_keys)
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
    p.add_argument('--cases', type=Path,
                   default=Path(__file__).resolve().parent / 'eval.jsonl')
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
    import torch
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration, set_seed
    if not torch.cuda.is_available():
        p.error('Ministral 3 8B requires suitable GPU hardware')
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
    verify_pin(tok)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        a.model_dir, dtype=torch.bfloat16, local_files_only=True).to('cuda')
    if a.adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter_dir, local_files_only=True)
    model.eval()
    raw_path = a.out.with_suffix('.raw.jsonl')
    n_valid = 0
    with a.out.open('x') as f, raw_path.open('x') as rf, torch.inference_mode():
        for row in load_cases(a.cases):
            messages = [{'role': 'system', 'content': PINNED_SYSTEM_PROMPT},
                        {'role': 'user', 'content': f"{PROMPT}\n\n{row['case']}"}]
            rendered = tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            if PINNED_SYSTEM_PROMPT not in rendered:
                print(f"FATAL: pinned system prompt missing from render for {row['id']}",
                      file=sys.stderr)
                sys.exit(2)
            inputs = tok.apply_chat_template(
                messages, add_generation_prompt=True,
                return_dict=True, return_tensors='pt').to('cuda')
            ids = model.generate(**inputs, max_new_tokens=256, do_sample=True,
                                 temperature=0.2, top_p=0.95)
            generated = tok.decode(ids[0, inputs['input_ids'].shape[1]:],
                                   skip_special_tokens=False)
            rf.write(json.dumps({'id': row['id'], 'raw': generated}) + '\n')
            # Assistant span ends at </s>; the marker [/INST] opens it.
            answer = generated.split('</s>', 1)[0]
            if '[/INST]' in answer:
                answer = answer.rsplit('[/INST]', 1)[-1]
            verdict = decode_verdict(answer)
            n_valid += bool(verdict)
            f.write(json.dumps({'id': row['id'], **verdict}) + '\n')
    print(json.dumps({'model_dir': str(a.model_dir),
                      'adapter_dir': str(a.adapter_dir) if a.adapter_dir else None,
                      'seed': a.seed,
                      'cases': str(a.cases),
                      'system_prompt_pinned': PINNED_SYSTEM_PROMPT,
                      'pin_verified': True,
                      'n_cases': len(load_cases(a.cases)),
                      'n_valid': n_valid}, indent=2))


if __name__ == '__main__':
    main()
