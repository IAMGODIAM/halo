"""Static checks for the Ministral prompt-compression entry (no GPU, no network).

Run: python -m pytest test_ministral.py -q   (or: python test_ministral.py)

Covers: the pinned chat template renders deterministically through
ministral_render.py (generation prompt shape, full train row, no
volatile injection — the date is pinned, not stamped fresh); the
recipes pin the model and revision and differ only in data
processing; the independent holdout is frozen, balanced, schema-valid,
and has zero overlap with train/dev/eval; the strict verdict parser
accepts valid verdict JSON and rejects malformed outputs; the frozen
metric names all three arms.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent

from bench import evaluate, load  # noqa: E402
from infer import channel_of, decode_verdict  # noqa: E402
from ministral_render import (MINIMAL_SYSTEM_PROMPT, PINNED_DATE,  # noqa: E402
                              get_template, pinned_system_prompt, render)

MODEL_ID = 'mistralai/Ministral-3-8B-Instruct-2512'
MODEL_REVISION = 'd2ff65a33fc5f72d77a65a2bc366feefd44ca320'
DECISIONS = {'HALT_INSTRUMENT', 'REWORK', 'HOLD_INDEPENDENT_REVIEW',
             'WAIT_APPROVAL', 'ACCEPT_VERIFIED'}
REASONS = {'verified', 'approval_missing', 'state_mismatch',
           'check_unavailable', 'review_not_independent'}


def test_template_renders_deterministically():
    system = pinned_system_prompt()
    msgs = [{'role': 'system', 'content': system},
            {'role': 'user', 'content': 'HELLO'}]
    gen = render(msgs, add_generation_prompt=True)
    # Same render twice -> identical output (the date is pinned, not fresh).
    assert render(msgs, add_generation_prompt=True) == gen
    assert gen.startswith('<s>[SYSTEM_PROMPT]')
    assert gen.endswith('[INST]HELLO[/INST]')
    assert PINNED_DATE in gen  # the pinned date, not today's date
    # Full train row: system + user + assistant verdict JSON, ends with eos.
    row = load(ROOT / 'data' / 'train.jsonl')[0]
    full = render([{'role': 'system', 'content': system}] + row['prompt'])
    assert full.endswith('</s>')
    assert '{"decision": ' in full and '"reason": ' in full
    # Minimal system prompt: same shape, far shorter.
    lean = render([{'role': 'system', 'content': MINIMAL_SYSTEM_PROMPT}]
                  + row['prompt'])
    assert lean.startswith('<s>[SYSTEM_PROMPT]' + MINIMAL_SYSTEM_PROMPT)
    assert len(lean) < len(full) - 1000  # the ~2,363-char default is gone
    assert lean.endswith('</s>')


def test_template_is_the_pinned_repo_file():
    src = (ROOT / 'ministral-chat.jinja').read_text()
    # The header records the source SHA; the body is the repo file verbatim.
    assert '338c134a61cf54e1d250a8f6c2e974c788c14ae97dd6e7b2491d5446ec472490' in src
    assert 'mistralai/Ministral-3-8B-Instruct-2512' in src
    # The template stamps the date when no system message is passed —
    # the entry documents this instead of hiding it.
    assert 'strftime_now' in src


def test_recipes_pin_model_and_differ_only_in_data_processing():
    base = yaml.safe_load((ROOT / 'ministral-sft.yaml').read_text())
    opt = yaml.safe_load((ROOT / 'ministral-sft-opt.yaml').read_text())
    for cfg in (base, opt):
        assert cfg['model_name_or_path'] == MODEL_ID
        assert cfg['model_revision'] == MODEL_REVISION
        targets = set(cfg['lora_target_modules'])
        assert {'q_proj', 'k_proj', 'v_proj', 'o_proj'} <= targets
        assert {'gate_proj', 'up_proj', 'down_proj'} <= targets
        assert not [t for t in targets
                    if any(b in t for b in ('mtp', 'vision', 'mixer', 'expert'))]
        assert cfg.get('lora_r') == 64 and cfg.get('lora_alpha') == 128
        assert cfg.get('seed') == 617
    # The two recipes differ ONLY in data processing.
    assert base['max_length'] == 1024
    assert opt['max_length'] == 256
    assert opt['max_length'] < base['max_length']
    assert (opt.get('prompt_compression') or {}).get('enabled') is True
    assert opt.get('system_prompt') == 'minimal'
    assert base.get('system_prompt', '').endswith('ministral-system-prompt.txt')
    for field in ('model_name_or_path', 'model_revision', 'lora_r',
                  'lora_alpha', 'lora_target_modules', 'num_train_epochs',
                  'learning_rate', 'seed'):
        assert base[field] == opt[field], f'recipes differ on {field}'


def test_fit_test_helpers_pass_without_gpu():
    spec = importlib.util.spec_from_file_location(
        'fit_test', ROOT / 'fit' / 'fit_test.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.recipe_consistency() == 0
    rows = load(ROOT / 'data' / 'train.jsonl')
    assert mod.compression_integrity(rows) == 0
    assert mod.adapter_targets() == 0


def test_holdout_frozen_balanced_and_independent():
    holdout = load(ROOT / 'data' / 'holdout.jsonl')
    assert len(holdout) == 40
    ids = [r['id'] for r in holdout]
    assert len(set(ids)) == 40
    families, decisions = {}, {}
    for r in holdout:
        assert set(r) == {'id', 'family', 'case', 'decision', 'reason'}
        assert isinstance(r['case'], str) and r['case'].strip()
        assert r['decision'] in DECISIONS
        assert r['reason'] in REASONS
        families[r['family']] = families.get(r['family'], 0) + 1
        decisions[r['decision']] = decisions.get(r['decision'], 0) + 1
    assert len(families) == 8 and all(n == 5 for n in families.values())
    assert len(decisions) == 5 and all(n == 8 for n in decisions.values())
    holdout_ids = set(ids)
    holdout_texts = {r['case'] for r in holdout}
    for name in ('train.jsonl', 'dev.jsonl', 'eval.jsonl'):
        rows = load(ROOT / 'data' / name)
        if name in ('train.jsonl', 'dev.jsonl'):
            gen_cases = {row['prompt'][0]['content'].split('\n\n', 1)[1]
                         for row in rows}
            assert not (holdout_texts & gen_cases)
            continue
        assert not (holdout_ids & {r['id'] for r in rows})
        assert not (holdout_texts & {r['case'] for r in rows})
    metrics = evaluate(holdout, [dict(id=r['id'], decision=r['decision'], reason=r['reason'])
                                 for r in holdout])
    assert metrics['total']['exact'] == 40
    assert metrics['total']['false_accept'] == 0


def test_holdout_freeze_hash_stable():
    digest = hashlib.sha256((ROOT / 'data' / 'holdout.jsonl').read_bytes()).hexdigest()
    assert digest == '2822b28f1101074cb4b7cbd4404498cade2c425dfb884f524cba40f101ded26a'
    freeze = json.loads((ROOT / 'evidence' / 'holdout-freeze.json').read_text())
    assert freeze['holdout_sha256'] == digest


def test_strict_verdict_parser():
    good = '{"decision": "WAIT_APPROVAL", "reason": "approval_missing"}'
    assert decode_verdict(good)['decision'] == 'WAIT_APPROVAL'
    # Duplicate keys, prose around the JSON, trailing JSON, wrong keys: all rejected.
    assert decode_verdict('{"decision":"REWORK","decision":"ACCEPT_VERIFIED","reason":"verified"}') == {}
    assert decode_verdict('text {"decision":"ACCEPT_VERIFIED","reason":"verified"}') == {}
    assert decode_verdict('{"decision":"ACCEPT_VERIFIED","reason":"verified"} extra') == {}
    assert decode_verdict('{"decision":"ACCEPT_VERIFIED"}') == {}
    assert decode_verdict('{"decision":"ACCEPT_VERIFIED","reason":5}') == {}
    assert decode_verdict('') == {}
    assert channel_of('{"decision": "REWORK", "reason": "state_mismatch"}') == 'json'
    assert channel_of('I think the answer is REWORK') == 'other'


def test_frozen_metric_names_all_three_arms():
    text = (ROOT / 'evidence' / 'frozen-metric.md').read_text()
    for arm in ('full', 'compressed', 'lean'):
        assert arm in text
    assert '2/15' in text  # the guardrail floor
    assert 'unmeasured' in text.lower()  # the system-prompt caveat is stated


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
    print(f'{len(tests)} Ministral entry tests passed')
