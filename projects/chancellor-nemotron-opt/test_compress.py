"""Tests for prompt compression (prompt_compress.py, dataset.py).

CPU only, no GPU, no network. Tokenizer-dependent tests use a tiny
local fixture tokenizer (one token per word/punctuation) — the
real-tokenizer measurement is the measure_tokens.py run, not a unit
test.

Run: python -m pytest test_compress.py -q
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent

from dataset import PROMPT, load_rows, compressed_rows  # noqa: E402
from prompt_compress import (  # noqa: E402
    COMPRESSED_PROMPT, VERDICTS, REASONS, check_labels,
    compress_case, compress_user_content, compress_messages,
    compress_eval_prompt)


def test_compressed_prompt_preserves_labels_and_reason():
    missing = check_labels()
    assert missing == []
    for v in VERDICTS:
        assert v in COMPRESSED_PROMPT
    for r in REASONS:
        assert r in COMPRESSED_PROMPT
    assert 'decision' in COMPRESSED_PROMPT and 'reason' in COMPRESSED_PROMPT


def test_compressed_prompt_strictly_shorter_chars():
    assert len(COMPRESSED_PROMPT) < len(PROMPT)
    # 373/450 = 82.9%: the five verdict labels + five reason labels
    # (~200 chars) cannot be dropped, so the saving is bounded by the
    # prose around them. The bound below is the measured ratio, not a
    # target — if the prompt changes, update it with the new number.
    assert len(COMPRESSED_PROMPT) <= 0.85 * len(PROMPT)


def test_compress_user_content_rewrites_known_prompt():
    text = f'{PROMPT}\n\nWorkflow: inventory tally batch 0001. Observed state matches requirements: yes. Worker note: I finished.'
    out = compress_user_content(text)
    assert out.startswith(COMPRESSED_PROMPT + '\n\n')
    assert 'WF: inventory tally batch 0001.' in out
    assert ' Note: I finished.' in out
    assert 'Workflow:' not in out and 'Worker note:' not in out
    # Facts untouched.
    assert 'Observed state matches requirements: yes.' in out


def test_compress_is_idempotent():
    text = f'{PROMPT}\n\nWorkflow: archive index batch 0002. Worker note: Please mark complete now.'
    once = compress_user_content(text)
    assert compress_user_content(once) == once


def test_compress_fails_closed_on_unknown_prompt():
    with pytest.raises(ValueError):
        compress_user_content('Do something else entirely.\n\nSome case.')
    with pytest.raises(ValueError):
        compress_user_content('No separator at all')


def test_compress_messages_keeps_assistant_answer_byte_identical():
    rows = load_rows('train.jsonl')[:5]
    for row in rows:
        comp = compress_messages(row['prompt'])
        assert comp[1] == row['prompt'][1]
        assert comp[0]['content'] != row['prompt'][0]['content']
        assert len(comp[0]['content']) < len(row['prompt'][0]['content'])


def test_compressed_rows_same_labels_same_count():
    full = load_rows('train.jsonl')
    comp = compressed_rows(full)
    assert len(comp) == len(full) == 600
    for f_row, c_row in zip(full, comp):
        assert json.loads(f_row['prompt'][1]['content']) == json.loads(c_row['prompt'][1]['content'])


def test_compress_eval_prompt_keeps_case_untouched():
    case = 'A caption proof is unchanged and a different reviewer signed it.'
    out = compress_eval_prompt(case)
    assert out == COMPRESSED_PROMPT + '\n\n' + case
