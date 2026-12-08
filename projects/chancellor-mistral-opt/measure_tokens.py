"""Measure rendered token counts, full vs compressed vs lean — CPU only.

Loads the REAL Ministral (Tekken) tokenizer and renders every
training / eval example through the pinned Ministral chat template,
then counts tokens. Three arms (see evidence/frozen-metric.md):

* full — base recipe rendering: full instruction + uncompressed case
  + the pinned default system prompt.
* compressed — compressed instruction + compacted case + the pinned
  default system prompt (isolates the user-turn saving).
* lean — the opt recipe rendering: compressed instruction + compacted
  case + the minimal judge system line.

Writes evidence/token-measurements.json (provenance + all runs) and
appends one R4 hash-chained receipt per run to
evidence/receipts.jsonl. The tokenizer is deterministic, so the three
runs are expected to agree exactly; all three are recorded.

Usage (from the project root, with the venv from the build notes):
  python measure_tokens.py [--tokenizer PATH] [--runs 3] [--cross-check]

The tokenizer file is NOT in the pushed tree (17 MB). Fetch it with:
  curl -sL -o <path>/tokenizer.json \
    https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512/resolve/main/tokenizer.json
Default path: ~/workspace/halo-entry/.venvs/opt-mistral/tokenizer.json
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench import load  # noqa: E402
from dataset import PROMPT, ROOT  # noqa: E402
from ministral_render import (MINIMAL_SYSTEM_PROMPT, pinned_system_prompt,  # noqa: E402
                              render)
from receipts import append_receipt  # noqa: E402

MODEL_ID = 'mistralai/Ministral-3-8B-Instruct-2512'
TOKENIZER_URL = ('https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512'
                 '/resolve/main/tokenizer.json')
TEMPLATE_URL = ('https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512'
                '/resolve/main/chat_template.jinja')
SYSTEM_URL = ('https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512'
              '/resolve/main/SYSTEM_PROMPT.txt')
DEFAULT_TOKENIZER = (Path(__file__).resolve().parents[3]
                     / '.venvs' / 'opt-mistral' / 'tokenizer.json')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(lengths):
    n = len(lengths)
    return {'n': n, 'mean': round(sum(lengths) / n, 2),
            'max': max(lengths), 'min': min(lengths),
            'total': sum(lengths)}


def build_examples(rows, *, compressed, system):
    """Render every row to its full training-example text."""
    out = []
    if 'prompt' in rows[0]:
        pairs = [(r['prompt'][0]['content'], r['prompt'][1]['content']) for r in rows]
    else:  # eval/holdout case rows: build the user turn + verdict JSON
        pairs = [(f"{PROMPT}\n\n{r['case']}",
                  json.dumps({'decision': r['decision'], 'reason': r['reason']},
                             separators=(', ', ': '))) for r in rows]
    if compressed:
        from prompt_compress import compress_user_content
        pairs = [(compress_user_content(u)[0], a) for u, a in pairs]
    for user_content, assistant_content in pairs:
        messages = [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': user_content},
                    {'role': 'assistant', 'content': assistant_content}]
        out.append(render(messages))
    return out


def user_prompt_lengths(rows, *, compressed, tokenize):
    """Bare user-turn token counts (no template, no system, no answer)."""
    if 'prompt' in rows[0]:
        texts = [r['prompt'][0]['content'] for r in rows]
    else:
        texts = [f"{PROMPT}\n\n{r['case']}" for r in rows]
    if compressed:
        from prompt_compress import compress_user_content
        texts = [compress_user_content(t)[0] for t in texts]
    return [len(tokenize(t)) for t in texts]


def cross_check(tokenize):
    """Compare the jinja render against mistral-common's own encoder.

    mistral-common's encode_chat_completion only serves user-last
    conversations, so the check runs on generation prompts
    (system + user, no assistant turn) for the first 3 train rows.
    Returns a dict; a failure is recorded, not hidden.
    """
    try:
        from mistral_common.protocol.instruct.messages import (
            SystemMessage, UserMessage)
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        import mistral_common
    except Exception as e:  # noqa: BLE001
        return {'status': 'skipped', 'reason': f'mistral-common unavailable: {e}'}
    try:
        mt = MistralTokenizer.from_hf_hub(MODEL_ID)
        rows = load(ROOT / 'data' / 'train.jsonl')[:3]
        system = pinned_system_prompt()
        checked, mismatches = 0, []
        for row in rows:
            user = row['prompt'][0]['content']
            req = ChatCompletionRequest(
                messages=[SystemMessage(content=system), UserMessage(content=user)],
                model='ministral-3-8b-instruct-2512')
            mc_n = len(mt.encode_chat_completion(req).tokens)
            ours = render([{'role': 'system', 'content': system},
                           {'role': 'user', 'content': user}],
                          add_generation_prompt=True)
            ours_n = len(tokenize(ours))
            checked += 1
            if mc_n != ours_n:
                mismatches.append({'mistral_common': mc_n, 'jinja_render': ours_n})
        return {'status': 'ok' if not mismatches else 'MISMATCH',
                'mistral_common_version': getattr(mistral_common, '__version__', 'unknown'),
                'generation_prompts_checked': checked, 'mismatches': mismatches}
    except Exception as e:  # noqa: BLE001
        return {'status': 'failed', 'reason': str(e)}


def measure(tokenizer_path, runs, do_cross_check):
    from tokenizers import Tokenizer
    import tokenizers as tokenizers_pkg
    tok = Tokenizer.from_file(str(tokenizer_path))

    def tokenize(text):
        return tok.encode(text).ids

    system = pinned_system_prompt()
    splits = {}
    for name in ('train.jsonl', 'dev.jsonl', 'eval.jsonl'):
        splits[name.split('.')[0]] = load(ROOT / 'data' / name)
    run_records = []
    for run in range(1, runs + 1):
        arms = {}
        for arm, compressed, sys_text in (
                ('full', False, system),
                ('compressed', True, system),
                ('lean', True, MINIMAL_SYSTEM_PROMPT)):
            per_split = {}
            for name, rows in splits.items():
                texts = build_examples(rows, compressed=compressed, system=sys_text)
                per_split[name] = stats([len(tokenize(t)) for t in texts])
            # Bare user-prompt-only counts, train split.
            per_split['user_prompt_only_train'] = stats(
                user_prompt_lengths(splits['train'], compressed=compressed,
                                    tokenize=tokenize))
            arms[arm] = per_split
        run_records.append({
            'run': run,
            'timestamp_utc': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
            'arms': arms,
        })
        # One receipt per run.
        full_mean = arms['full']['train']['mean']
        lean_mean = arms['lean']['train']['mean']
        append_receipt(
            ROOT / 'evidence' / 'receipts.jsonl',
            did='did:e5key:shalom', scope='halo.entry.opt-mistral',
            action='measure.tokens',
            rationale=(f"run {run}/{runs}: train mean tokens/example "
                       f"full {full_mean} lean {lean_mean} "
                       f"(saving {round(full_mean - lean_mean, 2)}); "
                       f"max full {arms['full']['train']['max']} "
                       f"lean {arms['lean']['train']['max']}"),
            parent_provenance='evidence/token-measurements.json')
    out = {
        'metric': ('mean tokens per rendered training example (train 600) '
                   '+ max seq len; arms full / compressed / lean'),
        'frozen_metric': 'evidence/frozen-metric.md',
        'model': MODEL_ID,
        'tokenizer': {
            'source': TOKENIZER_URL,
            'sha256': sha256(tokenizer_path),
            'path': str(tokenizer_path),
            'library': f"tokenizers {tokenizers_pkg.__version__}",
            'vocab_size': tok.get_vocab_size(),
        },
        'template': {
            'source': TEMPLATE_URL,
            'sha256_as_downloaded': '338c134a61cf54e1d250a8f6c2e974c788c14ae97dd6e7b2491d5446ec472490',
            'sha256_pinned_file': sha256(ROOT / 'ministral-chat.jinja'),
            'render': 'ministral_render.py, strftime_now pinned to 2026-12-08',
        },
        'system_prompt': {
            'source': SYSTEM_URL,
            'sha256': sha256(ROOT / 'ministral-system-prompt.txt'),
            'pinned_dates': {'today': '2026-12-08', 'yesterday': '2026-12-07'},
            'bare_tokens': len(tokenize(system)),
        },
        'minimal_system_prompt': {
            'text': MINIMAL_SYSTEM_PROMPT,
            'bare_tokens': len(tokenize(MINIMAL_SYSTEM_PROMPT)),
        },
        'cross_check': cross_check(tokenize) if do_cross_check else {'status': 'not run'},
        'runs': run_records,
    }
    (ROOT / 'evidence' / 'token-measurements.json').write_text(
        json.dumps(out, indent=2) + '\n')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tokenizer', type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--cross-check', action='store_true')
    args = p.parse_args()
    if not args.tokenizer.exists():
        p.error(f'tokenizer not found: {args.tokenizer} — fetch it with:\n'
                f'  curl -sL -o {args.tokenizer} {TOKENIZER_URL}')
    out = measure(args.tokenizer, args.runs, args.cross_check)
    for run in out['runs']:
        arms = run['arms']
        print(f"run {run['run']}: train mean full {arms['full']['train']['mean']} "
              f"compressed {arms['compressed']['train']['mean']} "
              f"lean {arms['lean']['train']['mean']} | "
              f"max full {arms['full']['train']['max']} "
              f"lean {arms['lean']['train']['max']}")
    print('wrote evidence/token-measurements.json + receipt per run')


if __name__ == '__main__':
    main()
