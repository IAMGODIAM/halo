"""Tests for the strict verdict parser (infer.py decode_verdict).

CPU only, no GPU, no network. The parser is the constrained-decoding
format validator: a model completion is accepted only if it is
exactly one JSON object with exactly the keys decision + reason,
string values, no duplicate keys, no prose, no trailing JSON.

Run: python -m pytest test_verdict.py -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from infer import decode_verdict, strip_think, channel_of  # noqa: E402


def test_valid_verdict_json_passes():
    out = decode_verdict('{"decision": "ACCEPT_VERIFIED", "reason": "verified"}')
    assert out == {'decision': 'ACCEPT_VERIFIED', 'reason': 'verified'}


def test_valid_verdict_with_whitespace_passes():
    out = decode_verdict('  \n{"decision": "REWORK", "reason": "state_mismatch"}  \n')
    assert out == {'decision': 'REWORK', 'reason': 'state_mismatch'}


def test_prose_rejected():
    assert decode_verdict('I think the answer is ACCEPT_VERIFIED.') == {}
    assert decode_verdict('') == {}


def test_trailing_json_rejected():
    assert decode_verdict('{"decision": "REWORK", "reason": "state_mismatch"} {"decision": "REWORK", "reason": "state_mismatch"}') == {}
    assert decode_verdict('{"decision": "REWORK", "reason": "state_mismatch"} extra') == {}


def test_duplicate_keys_rejected():
    assert decode_verdict('{"decision": "REWORK", "decision": "REWORK", "reason": "state_mismatch"}') == {}


def test_wrong_or_missing_keys_rejected():
    assert decode_verdict('{"decision": "REWORK"}') == {}
    assert decode_verdict('{"decision": "REWORK", "reason": "state_mismatch", "extra": "x"}') == {}
    assert decode_verdict('{"verdict": "REWORK", "reason": "state_mismatch"}') == {}


def test_non_string_values_rejected():
    assert decode_verdict('{"decision": 1, "reason": "state_mismatch"}') == {}
    assert decode_verdict('{"decision": "REWORK", "reason": null}') == {}


def test_malformed_json_rejected():
    assert decode_verdict('{decision: REWORK}') == {}
    assert decode_verdict('{"decision": "REWORK", "reason": }') == {}


def test_strip_think_drops_leading_think_block():
    assert strip_think('<think>some reasoning</think>{"decision": "REWORK", "reason": "state_mismatch"}') == \
        '{"decision": "REWORK", "reason": "state_mismatch"}'
    assert strip_think('{"decision": "REWORK", "reason": "state_mismatch"}') == \
        '{"decision": "REWORK", "reason": "state_mismatch"}'


def test_channel_of_classifies_opening():
    assert channel_of('{"decision": "REWORK"}') == 'json'
    assert channel_of('<think>hmm</think>{"decision": "REWORK"}') == 'think'
    assert channel_of('  The answer is') == 'other'
