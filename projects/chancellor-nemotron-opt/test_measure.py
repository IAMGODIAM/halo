"""Tests for token measurement (measure_tokens.py).

CPU only, no GPU, no network. Tokenizer-dependent tests use a tiny
local fixture tokenizer (one token per word/punctuation) — the
real-tokenizer measurement is the measure_tokens.py run with the
Nemotron tokenizer, not a unit test.

Run: python -m pytest test_measure.py -q
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent

from bench import load  # noqa: E402
from dataset import PROMPT, load_rows  # noqa: E402
from measure_tokens import measure, eval_rows_as_train_rows  # noqa: E402


class WordTokenizer:
    """Fixture tokenizer: one token per word, punctuation its own token.

    Deterministic, no network, no model. It cannot prove the real
    saving — only that compression shortens the text in a way any
    tokenizer would see. The real numbers come from measure_tokens.py
    with the Nemotron tokenizer.
    """
    def encode(self, text):
        toks = re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text)

        class Enc:
            pass
        enc = Enc()
        enc.ids = list(range(len(toks)))
        enc.tokens = toks
        return enc


class FakeTemplate:
    """Minimal stand-in for the pinned chat template: renders messages
    in order, so the prompt text is what gets counted."""
    def render(self, messages, add_generation_prompt=False, enable_thinking=False):
        return '\n'.join(f"{m['role']}: {m['content']}" for m in messages)


def test_compressed_strictly_shorter_in_tokens_fixture():
    tok, tpl = WordTokenizer(), FakeTemplate()
    rows = load_rows('train.jsonl')[:20]
    full = measure(tok, rows, tpl, compressed=False)
    comp = measure(tok, rows, tpl, compressed=True)
    assert comp['mean_tokens'] < full['mean_tokens']
    assert comp['max_tokens'] < full['max_tokens']
    assert comp['total_tokens'] < full['total_tokens']


def test_measure_stats_shape():
    tok, tpl = WordTokenizer(), FakeTemplate()
    rows = load_rows('dev.jsonl')[:10]
    stats = measure(tok, rows, tpl, compressed=True)
    assert stats['n'] == 10
    assert stats['mean_tokens'] > 0
    assert stats['min_tokens'] <= stats['mean_tokens'] <= stats['max_tokens']
    assert stats['mean_chars'] > 0


def test_measure_is_deterministic():
    tok, tpl = WordTokenizer(), FakeTemplate()
    rows = load_rows('train.jsonl')[:30]
    assert measure(tok, rows, tpl, compressed=True) == measure(tok, rows, tpl, compressed=True)
    assert measure(tok, rows, tpl, compressed=False) == measure(tok, rows, tpl, compressed=False)


def test_eval_rows_convert_to_train_shape():
    cases = load(ROOT / 'data/eval.jsonl')
    rows = eval_rows_as_train_rows(cases)
    assert len(rows) == 15
    assert rows[0]['prompt'][0]['content'].startswith(PROMPT + '\n\n')
    assert json.loads(rows[0]['prompt'][1]['content']) == {
        'decision': cases[0]['decision'], 'reason': cases[0]['reason']}
