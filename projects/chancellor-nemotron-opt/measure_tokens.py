"""Measure tokens: full vs compressed Chancellor Judge prompts.

opt-nemotron entry. Loads the REAL Nemotron tokenizer
(tokenizer.json from nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
at the pinned revision, no auth) and counts tokens of the rendered
full training text — user prompt + assistant answer through the
pinned nemotron-chat.jinja with enable_thinking=False, exactly as
the SFT recipe feeds the model — for the full prompt and the
compressed prompt, on train (600), dev (40), and eval (15).

Determinism: the tokenizer is deterministic, so repeats are a
reproducibility check. Run this script 3 times; each run appends a
record to evidence/token-measurements.json and the script verifies
all recorded runs agree exactly. Any disagreement fails the run.

Each run appends a hash-chained R4 v3 receipt
(evidence/receipts.jsonl) naming the measurement file and its
SHA-256, and rewrites the (unsigned) checkpoint.

Usage (from this directory, in the opt-nemotron venv):
    python measure_tokens.py --tokenizer \\
        ~/workspace/halo-entry/.venvs/opt-nemotron/tokenizer.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import ROOT, PROMPT, load_rows  # noqa: E402
from prompt_compress import COMPRESSED_PROMPT, compress_messages  # noqa: E402
from receipts import append_receipt, verify_log, write_checkpoint  # noqa: E402

TOKENIZER_SOURCE_URL = (
    'https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'
    '/resolve/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/tokenizer.json')
MODEL_ID = 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'
MODEL_REVISION = 'a9904d24bcc1d289a1950fa9d2b978c47cf903b9'
SPLITS = ('train', 'dev', 'eval')


def render_row(messages, template):
    """Render a train row through the pinned template, thinking off."""
    return template.render(messages=messages, add_generation_prompt=False,
                           enable_thinking=False)


def measure(tokenizer, rows, template, compressed=False):
    """Token counts for rendered rows. ``tokenizer`` needs .encode(t).ids.

    Returns per-row counts plus summary stats. The rendered text is
    the full training text (user + assistant answer), not the prompt
    alone — the assistant answer is identical in both arms, so the
    difference isolates the prompt saving.
    """
    counts = []
    char_counts = []
    for row in rows:
        messages = compress_messages(row['prompt']) if compressed else row['prompt']
        text = render_row(messages, template)
        counts.append(len(tokenizer.encode(text).ids))
        char_counts.append(len(text))
    n = len(counts)
    total = sum(counts)
    return {
        'n': n,
        'total_tokens': total,
        'mean_tokens': total / n if n else 0,
        'max_tokens': max(counts) if counts else 0,
        'min_tokens': min(counts) if counts else 0,
        'mean_chars': sum(char_counts) / n if n else 0,
        'max_chars': max(char_counts) if char_counts else 0,
    }


def eval_rows_as_train_rows(rows):
    """Eval/holdout rows ({id, family, case, decision, reason}) as
    train-shaped rows so they render through the same path."""
    out = []
    for r in rows:
        out.append({'prompt': [
            {'role': 'user', 'content': f"{PROMPT}\n\n{r['case']}"},
            {'role': 'assistant',
             'content': json.dumps({'decision': r['decision'], 'reason': r['reason']})},
        ]})
    return out


def load_template():
    import jinja2
    src = (ROOT / 'nemotron-chat.jinja').read_text()
    return jinja2.Environment().from_string(src)


def run(tokenizer_path):
    from tokenizers import Tokenizer
    tokenizer_path = Path(tokenizer_path)
    if not tokenizer_path.is_file():
        raise SystemExit(f'tokenizer file not found: {tokenizer_path}')
    sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    template = load_template()
    result = {
        'model': MODEL_ID,
        'model_revision': MODEL_REVISION,
        'tokenizer_source_url': TOKENIZER_SOURCE_URL,
        'tokenizer_sha256': sha,
        'tokenizer_vocab_size': tokenizer.get_vocab_size(),
        'prompt_chars_full': len(PROMPT),
        'prompt_chars_compressed': len(COMPRESSED_PROMPT),
        'splits': {},
    }
    for split in SPLITS:
        rows = load_rows(f'{split}.jsonl')
        if split == 'eval':
            rows = eval_rows_as_train_rows(rows)
        result['splits'][split] = {
            'full': measure(tokenizer, rows, template, compressed=False),
            'compressed': measure(tokenizer, rows, template, compressed=True),
        }
    for split in SPLITS:
        f, c = result['splits'][split]['full'], result['splits'][split]['compressed']
        result['splits'][split]['saving'] = {
            'mean_tokens_saved': f['mean_tokens'] - c['mean_tokens'],
            'mean_tokens_saved_pct': 100 * (f['mean_tokens'] - c['mean_tokens']) / f['mean_tokens'],
            'max_tokens_saved': f['max_tokens'] - c['max_tokens'],
            'total_tokens_saved_per_epoch': (f['mean_tokens'] - c['mean_tokens']) * f['n'],
        }
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--tokenizer', required=True, type=Path)
    cli.add_argument('--out', type=Path, default=ROOT / 'evidence/token-measurements.json')
    cli.add_argument('--receipts-log', type=Path, default=ROOT / 'evidence/receipts.jsonl')
    cli.add_argument('--checkpoint', type=Path, default=ROOT / 'evidence/checkpoint.json')
    args = cli.parse_args()
    result = run(args.tokenizer)
    out_path = args.out
    if out_path.exists():
        prior = json.loads(out_path.read_text())
        if prior.get('tokenizer_sha256') != result['tokenizer_sha256']:
            print('ERROR: tokenizer SHA changed since the previous run — refusing to mix runs',
                  file=sys.stderr)
            return 1
        runs = prior['runs']
    else:
        runs = []
    runs.append(result)
    # Determinism check: every recorded run must agree exactly.
    first = json.dumps(runs[0], sort_keys=True)
    for i, r in enumerate(runs[1:], start=1):
        if json.dumps(r, sort_keys=True) != first:
            print(f'ERROR: run {i} disagrees with run 0 — measurement is not deterministic',
                  file=sys.stderr)
            return 1
    payload = {'tokenizer_sha256': result['tokenizer_sha256'],
               'tokenizer_source_url': TOKENIZER_SOURCE_URL,
               'model': MODEL_ID, 'model_revision': MODEL_REVISION,
               'runs': runs}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + '\n')
    run_no = len(runs)
    train = result['splits']['train']
    entry = append_receipt(
        args.receipts_log, did='did:e5key:shalom', scope='halo.entry.opt-nemotron',
        action='measure.tokens',
        rationale=(f"run {run_no}: train mean {train['full']['mean_tokens']:.2f} -> "
                   f"{train['compressed']['mean_tokens']:.2f} tokens/example "
                   f"({train['saving']['mean_tokens_saved_pct']:.1f}% saved), "
                   f"max {train['full']['max_tokens']} -> {train['compressed']['max_tokens']}; "
                   f"measurements sha256 {hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]}..."),
        cost='0')
    write_checkpoint(args.receipts_log, args.checkpoint)
    report = verify_log(args.receipts_log)
    print(json.dumps({'run': run_no, 'runs_agree': True,
                      'train_mean_full': train['full']['mean_tokens'],
                      'train_mean_compressed': train['compressed']['mean_tokens'],
                      'train_max_full': train['full']['max_tokens'],
                      'train_max_compressed': train['compressed']['max_tokens'],
                      'receipt_seq': entry['seq'], 'receipts_verified': report['verified'],
                      'out': str(out_path)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
