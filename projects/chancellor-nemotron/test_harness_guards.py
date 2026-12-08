"""CPU guard tests for the Nemotron port.

Port of the ft-meta Chancellor test_harness_guards.py (Sarah, IAMGODIAM/halo
projects/chancellor/test_harness_guards.py), adapted to the Nemotron
port's shapes. Each test guards a defect class the ft-meta review
found, on CPU, without a GPU:

  1. bench counts an out-of-enum verdict as invalid (it previously
     checked field types only, so a nonsense label scored as valid
     syntax) — the scorer is shared verbatim, so this guard applies
     unchanged;
  2. the fit preflight renders message LISTS through the chat template
     and tokenizes STRINGS (v1 passed the list to the tokenizer) —
     here the render is checked against the pinned nemotron-chat.jinja
     directly, since the port's preflight loads its own tokenizer;
  3. run_fit_test.sh never advances on a non-measurement exit code
     (v1 treated exit 137 as a misfit and ran the next step) — here
     the script has one step under `set -e`, so a killed fit test must
     exit non-zero and never print a FITS line.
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

    def __init__(self, template):
        import jinja2
        self.template = jinja2.Environment().from_string(template)

    def apply_chat_template(self, messages, chat_template=None, tokenize=False,
                            add_generation_prompt=False, enable_thinking=False):
        assert isinstance(messages, list) and all(
            isinstance(m, dict) and 'role' in m and 'content' in m
            for m in messages), f'expected message list, got {type(messages)}'
        return self.template.render(messages=messages,
                                    add_generation_prompt=add_generation_prompt,
                                    enable_thinking=enable_thinking)

    def __call__(self, text, **kw):
        assert isinstance(text, str), f'tokenizer must receive str, got {type(text)}'
        return {'input_ids': list(range(len(text.split())))}


class TemplateRenderGuard(unittest.TestCase):
    def test_preflight_renders_message_lists_and_tokenizes_strings(self):
        template = (ROOT / 'nemotron-chat.jinja').read_text()
        tok = FakeTok(template)
        rows = load(ROOT / 'data/train.jsonl')[:25]
        from dataset import PROMPT
        for r in rows:
            messages = [
                {'role': 'user', 'content': f"{PROMPT}\n\n{r['prompt'][0]['content'].split(chr(10) + chr(10), 1)[1]}"},
                {'role': 'assistant', 'content': r['prompt'][1]['content']},
            ]
            text = tok.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=False,
                                           enable_thinking=False)
            self.assertIsInstance(text, str)
            self.assertIn('<|im_start|>assistant', text)
            ids = tok(text, add_special_tokens=False)['input_ids']
            self.assertTrue(len(ids) > 0)


class RunnerExitDiscipline(unittest.TestCase):
    def test_killed_step_does_not_advance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fit = root / 'fit'
            fit.mkdir()
            (fit / 'run_fit_test.sh').write_text(
                (ROOT / 'fit/run_fit_test.sh').read_text())
            # The staging block is skipped: a base dir already exists.
            (root / 'checkpoints/chancellor-judge-nemotron-base').mkdir(parents=True)
            shimdir = root / 'shim'
            shimdir.mkdir()
            # Fake `python`: creates a minimal venv, then dies 137 on any
            # fit_test.py invocation, and delegates everything else.
            (shimdir / 'python').write_text(
                '#!/usr/bin/env bash\n'
                'if [[ "$1" == "-m" && "$2" == "venv" ]]; then\n'
                '  mkdir -p "$3/bin"\n'
                '  printf "#!/usr/bin/env bash\\n: \\n" > "$3/bin/activate"\n'
                '  ln -sf "$(command -v python3)" "$3/bin/python"\n'
                '  exit 0\n'
                'fi\n'
                'for a in "$@"; do case "$a" in *fit_test.py*) exit 137;; esac; done\n'
                'exec python3 "$@"\n')
            (shimdir / 'python').chmod(0o755)
            # Fake `pip`: the install step must not reach the network.
            (shimdir / 'pip').write_text('#!/usr/bin/env bash\nexit 0\n')
            (shimdir / 'pip').chmod(0o755)
            env = dict(os.environ, PATH=f'{shimdir}:{os.environ["PATH"]}')
            proc = subprocess.run(
                ['bash', str(fit / 'run_fit_test.sh')],
                capture_output=True, text=True, env=env, cwd=root)
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn('FITS', proc.stdout)
            self.assertNotIn('FITS', proc.stderr)


if __name__ == '__main__':
    unittest.main()
