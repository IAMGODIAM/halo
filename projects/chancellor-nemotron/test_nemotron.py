"""Static checks for the Nemotron port (no GPU, no network).

Run: python -m pytest test_nemotron.py -q   (or: python test_nemotron.py)

Covers: the pinned chat template parses and renders exactly as the
Hub template does (generation prompt with thinking off, full train
row, no volatile injection); the recipe pins the model and revision
and targets attention + Mamba mixer; the independent holdout is
frozen, balanced, schema-valid, and has zero overlap with
train/dev/eval; the eval script carries the rerun-resolver fix.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent

from bench import load, evaluate  # noqa: E402
from dataset import PROMPT  # noqa: E402

MODEL_ID = 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'
MODEL_REVISION = 'a9904d24bcc1d289a1950fa9d2b978c47cf903b9'
DECISIONS = {'HALT_INSTRUMENT', 'REWORK', 'HOLD_INDEPENDENT_REVIEW',
             'WAIT_APPROVAL', 'ACCEPT_VERIFIED'}
REASONS = {'verified', 'approval_missing', 'state_mismatch',
           'check_unavailable', 'review_not_independent'}


def test_template_parses_and_renders():
    import jinja2
    src = (ROOT / 'nemotron-chat.jinja').read_text()
    tpl = jinja2.Environment().from_string(src)
    # Generation prompt, thinking off — the judge path.
    out = tpl.render(messages=[{'role': 'user', 'content': 'HELLO'}],
                     add_generation_prompt=True, enable_thinking=False)
    assert out == ('<|im_start|>system\n<|im_end|>\n'
                   '<|im_start|>user\nHELLO<|im_end|>\n'
                   '<|im_start|>assistant\n<think></think>')
    # Generation prompt, thinking on (default) — opens a think block.
    out2 = tpl.render(messages=[{'role': 'user', 'content': 'HELLO'}],
                      add_generation_prompt=True)
    assert out2.endswith('<|im_start|>assistant\n<think>\n')
    # Full train row: user + assistant JSON answer.
    msgs = [{'role': 'user', 'content': 'PROMPT\n\nCASE'},
            {'role': 'assistant',
             'content': '{"decision": "ACCEPT_VERIFIED", "reason": "verified"}'}]
    out3 = tpl.render(messages=msgs, add_generation_prompt=False,
                      enable_thinking=False)
    assert out3 == ('<|im_start|>system\n<|im_end|>\n'
                    '<|im_start|>user\nPROMPT\n\nCASE<|im_end|>\n'
                    '<|im_start|>assistant\n<think></think>'
                    '{"decision": "ACCEPT_VERIFIED", "reason": "verified"}<|im_end|>\n')
    # No volatile injection (unlike the Glimmer template, which stamps the day).
    # The check runs on the template body, not the header comment above
    # it (which mentions the word "today" while stating it is absent).
    body = src.split('-#}', 1)[-1]
    assert 'Current date' not in body
    assert 'today' not in body.lower()


def test_recipe_pins_model_and_targets():
    cfg = yaml.safe_load((ROOT / 'nemotron-sft.yaml').read_text())
    assert cfg['model_name_or_path'] == MODEL_ID
    assert cfg['model_revision'] == MODEL_REVISION
    targets = set(cfg['lora_target_modules'])
    assert {'q_proj', 'k_proj', 'v_proj', 'o_proj'} <= targets
    assert {'in_proj', 'out_proj'} <= targets
    assert cfg.get('enable_thinking') is False
    assert cfg.get('max_length') == 1024
    assert cfg.get('lora_r') == 64 and cfg.get('lora_alpha') == 128
    fit = yaml.safe_load((ROOT / 'fit/nemotron-sft-h100fit.yaml').read_text())
    assert fit['model_name_or_path'] == MODEL_ID
    assert fit['model_revision'] == MODEL_REVISION
    assert fit['per_device_train_batch_size'] == 1
    assert fit['gradient_accumulation_steps'] == 16
    assert fit.get('gradient_checkpointing') is True


def test_holdout_frozen_balanced_and_independent():
    holdout = load(ROOT / 'data/holdout.jsonl')
    assert len(holdout) == 40
    ids = [r['id'] for r in holdout]
    assert len(set(ids)) == 40
    families = {}
    decisions = {}
    for r in holdout:
        assert set(r) == {'id', 'family', 'case', 'decision', 'reason'}
        assert isinstance(r['case'], str) and r['case'].strip()
        assert r['decision'] in DECISIONS
        assert r['reason'] in REASONS
        families.setdefault(r['family'], 0)
        families[r['family']] += 1
        decisions.setdefault(r['decision'], 0)
        decisions[r['decision']] += 1
    assert len(families) == 8 and all(n == 5 for n in families.values())
    assert len(decisions) == 5 and all(n == 8 for n in decisions.values())
    # Zero overlap with train/dev/eval, by id and by exact case text.
    holdout_ids = set(ids)
    holdout_texts = {r['case'] for r in holdout}
    for name in ('train.jsonl', 'dev.jsonl', 'eval.jsonl'):
        rows = load(ROOT / 'data' / name)
        if name in ('train.jsonl', 'dev.jsonl'):
            # Train/dev rows are prompt pairs, not case rows.
            gen_cases = set()
            for row in rows:
                user = row['prompt'][0]['content']
                gen_cases.add(user.split('\n\n', 1)[1])
            assert not (holdout_texts & gen_cases)
            continue
        assert not (holdout_ids & {r['id'] for r in rows})
        assert not (holdout_texts & {r['case'] for r in rows})
    # The holdout scores cleanly through the shared scorer.
    metrics = evaluate(holdout, [dict(id=r['id'], decision=r['decision'], reason=r['reason'])
                                 for r in holdout])
    assert metrics['total']['exact'] == 40
    assert metrics['total']['false_accept'] == 0


def test_eval_script_carries_resolver_fix():
    script = (ROOT / 'run_eval.sh').read_text()
    for token in ('valid_base', 'valid_adapter', 'hf_snapshot', 'token=False',
                  'model.safetensors.index.json', 'tokenizer.json',
                  'ADAPTER_REPO'):
        assert token in script, f'run_eval.sh missing {token}'
    # The resolver must check more than config.json (the live hole).
    assert script.count('config.json') >= 2
    # The base comes from the recipe, not a hardcoded repo: the script
    # reads model_name_or_path/model_revision out of the config yaml.
    assert "model_name_or_path" in script and "model_revision" in script
    assert 'CONFIG="projects/chancellor-nemotron/nemotron-sft.yaml"' in script


def test_receipt_chain_smoke():
    from receipts import append_receipt, verify_log
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / 'receipts.jsonl'
        append_receipt(log, did='did:e5key:shalom', scope='halo.entry.ft-nemotron',
                       action='eval.paired', rationale='seed 617, base, eval, 9/15')
        report = verify_log(log)
        assert report['verified'] is True and report['chained'] == 1


def test_holdout_freeze_hash_stable():
    digest = hashlib.sha256((ROOT / 'data/holdout.jsonl').read_bytes()).hexdigest()
    assert len(digest) == 64
    # The freeze receipt, when written by the paired-eval driver, must
    # match this digest. (The driver records it in evidence/holdout-freeze.json.)
    freeze = ROOT / 'evidence' / 'holdout-freeze.json'
    if freeze.exists():
        recorded = json.loads(freeze.read_text())
        assert recorded['holdout_sha256'] == digest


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
    print(f'{len(tests)} Nemotron port tests passed')
