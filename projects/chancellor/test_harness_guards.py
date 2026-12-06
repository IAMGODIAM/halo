"""CPU guard tests filed with Wabi's second-seat review (2026-12-06).

Each test guards a defect class the review found, on CPU, without a GPU:
  1. bench counts an out-of-enum verdict as invalid (it previously checked
     field types only, so a nonsense label scored as valid syntax);
  2. the fit test's preflight renders message LISTS through the chat
     template and tokenizes STRINGS (v1 passed the list to the tokenizer);
  3. run_fit_test.sh never advances on a non-measurement exit code
     (v1 treated exit 137 as a misfit and ran the next step).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'fit'))

from bench import evaluate, load  # noqa: E402


class BenchLabelGuard(unittest.TestCase):
    def test_out_of_enum_decision_is_invalid(self):
        cases = load(ROOT / 'data/eval.jsonl')
        preds = [{'id': c['id'], 'decision': 'NOT_A_VERDICT', 'reason': 'x'}
                 for c in cases]
        result = evaluate(cases, preds)
        self.assertEqual(result['total']['invalid_or_missing'], len(cases))
        self.assertEqual(result['total']['exact'], 0)


class FakeTok:
    """Mimics the tokenizer API the fit preflight uses; asserts types."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert isinstance(messages, list) and all(
            isinstance(m, dict) and 'role' in m and 'content' in m
            for m in messages), f'expected message list, got {type(messages)}'
        return ' '.join(m['content'] for m in messages)

    def __call__(self, text, **kw):
        assert isinstance(text, str), f'tokenizer must receive str, got {type(text)}'
        return {'input_ids': list(range(len(text.split())))}


class FitPreflightGuard(unittest.TestCase):
    def test_preflight_renders_message_lists(self):
        import fit_test
        rows = load(ROOT / 'data/train.jsonl')[:25]
        ok, stats = fit_test.preflight(FakeTok(), rows, 'prompt')
        self.assertTrue(ok)
        self.assertEqual(stats['rows'], 25)


class RunnerExitDiscipline(unittest.TestCase):
    def test_killed_step_does_not_advance(self):
        with tempfile.TemporaryDirectory() as td:
            shim = Path(td) / 'python'
            shim.write_text(
                '#!/usr/bin/env bash\n'
                'for a in "$@"; do [ "$a" = "--preflight" ] && exit 0; done\n'
                'exit 137\n')
            shim.chmod(0o755)
            env = dict(os.environ, PATH=f'{td}:{os.environ["PATH"]}')
            proc = subprocess.run(
                ['bash', str(ROOT / 'fit/run_fit_test.sh')],
                capture_output=True, text=True, env=env, cwd=ROOT)
            self.assertIn('STEP1 RUN FAILED', proc.stdout)
            self.assertNotIn('FIT STEP2', proc.stdout)
            self.assertEqual(proc.returncode, 1)


if __name__ == '__main__':
    unittest.main()
