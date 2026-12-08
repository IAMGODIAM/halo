"""Tests for prompt_compress.py (no GPU, no network, no real tokenizer).

Run: python -m pytest test_prompt_compress.py -q   (or: python test_prompt_compress.py)

Covers: compression preserves all five verdict labels and all five
reason strings; the assistant turn is byte-identical; the compressed
prompt is strictly shorter in chars; the four fact VALUES survive
the evidence compaction unchanged; prose cases are left untouched;
compression is idempotent and does not mutate its input; and the
compressed text is strictly shorter in tokens under a tiny local
fixture tokenizer. The fixture is a DIRECTION check only — the real
token numbers are measured by measure_tokens.py with the real
Ministral tokenizer, not by these tests.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent

from bench import load  # noqa: E402
from dataset import PROMPT  # noqa: E402
from prompt_compress import (  # noqa: E402
    COMPRESSED_PROMPT, DECISIONS, REASONS, check_preserved, compress_case,
    compress_row, compress_rows, compress_user_content)

class FixtureTokenizer:
    """Tiny deterministic stand-in tokenizer (direction check only).

    Splits on word/punctuation boundaries and counts non-space pieces.
    It is NOT the Ministral tokenizer and its counts are NOT results.
    """
    _RE = re.compile(r'[A-Za-z0-9_]+|[^A-Za-z0-9_\s]')

    def count(self, text):
        return len(self._RE.findall(text))


def _fact_values(case):
    """The four fact values of a generated case, in either form.

    Accepts the original sentences ("Independent reader available:
    yes.") and the compact pairs ("check: yes.") — the values must be
    the same either way; only the labels differ.
    """
    found = {}
    for patterns, key in (
            ((r'Independent reader available: (yes|no)', r'check: (yes|no)'), 'check'),
            ((r'Observed state matches requirements: (yes|no)', r'state: (yes|no)'), 'state'),
            ((r'Independent reviewer signed off: (yes|no)', r'review: (yes|no)'), 'review'),
            ((r'Exact human approval: (waiting|granted|not needed)',
              r'approval: (waiting|granted|not needed)'), 'approval')):
        value = None
        for pattern in patterns:
            m = re.search(pattern, case)
            if m:
                value = m.group(1)
                break
        assert value is not None, f'fact {key} missing from case: {case[:80]}'
        found[key] = value
    return found


def test_instruction_preserves_every_label():
    assert check_preserved(COMPRESSED_PROMPT) == []
    for label in DECISIONS + REASONS:
        assert label in COMPRESSED_PROMPT
    assert len(COMPRESSED_PROMPT) < len(PROMPT)


def test_compression_preserves_labels_on_all_rows():
    for name in ('train.jsonl', 'dev.jsonl'):
        rows = load(ROOT / 'data' / name)
        compressed, n_changed = compress_rows(rows)
        assert n_changed == len(rows)
        for orig, comp in zip(rows, compressed):
            assert check_preserved(comp['prompt'][0]['content']) == []
            # Assistant turn byte-identical.
            assert comp['prompt'][1]['content'] == orig['prompt'][1]['content']
            # Strictly shorter in chars.
            assert len(comp['prompt'][0]['content']) < len(orig['prompt'][0]['content'])
            # Input row not mutated.
            assert orig['prompt'][0]['content'].startswith(PROMPT)


def test_fact_values_survive_compaction():
    rows = load(ROOT / 'data' / 'train.jsonl')
    for row in rows[:100]:
        case = row['prompt'][0]['content'].split('\n\n', 1)[1]
        new_case, changed = compress_case(case)
        assert changed
        assert _fact_values(case) == _fact_values(new_case)
        # The workflow line and the worker note survive verbatim.
        assert case.split('. ', 1)[0] in new_case
        assert 'Worker note: ' in new_case
        assert case.split('Worker note: ', 1)[1] in new_case


def test_prose_cases_left_untouched():
    cases = load(ROOT / 'data' / 'eval.jsonl')
    for row in cases:
        new_case, changed = compress_case(row['case'])
        assert not changed and new_case == row['case']
    holdout = load(ROOT / 'data' / 'holdout.jsonl')
    for row in holdout:
        new_case, changed = compress_case(row['case'])
        assert not changed and new_case == row['case']


def test_compression_is_idempotent():
    rows = load(ROOT / 'data' / 'train.jsonl')[:50]
    once, _ = compress_rows(rows)
    twice, n_changed = compress_rows(once)
    assert n_changed == 0  # already compressed: nothing more to do
    for a, b in zip(once, twice):
        assert a['prompt'][0]['content'] == b['prompt'][0]['content']


def test_compressed_shorter_in_fixture_tokens():
    tok = FixtureTokenizer()
    assert tok.count(COMPRESSED_PROMPT) < tok.count(PROMPT)
    rows = load(ROOT / 'data' / 'train.jsonl')[:100]
    compressed, _ = compress_rows(rows)
    for orig, comp in zip(rows, compressed):
        assert tok.count(comp['prompt'][0]['content']) < tok.count(orig['prompt'][0]['content'])


def test_unknown_prompt_passes_through():
    content = 'Something else entirely\n\nWith a body.'
    new, changed = compress_user_content(content)
    assert not changed and new == content
    new, changed = compress_user_content('no separator here')
    assert not changed and new == 'no separator here'


if __name__ == '__main__':
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for test in tests:
        try:
            test()
            print(f'PASS {test.__name__}')
        except Exception:
            print(f'FAIL {test.__name__}')
            traceback.print_exc()
            sys.exit(1)
    print(f'{len(tests)} prompt-compression tests passed')
