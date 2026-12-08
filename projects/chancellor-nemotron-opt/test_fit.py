"""Test for the opt-recipe CPU preflight (fit/fit_test.py).

CPU only, no GPU, no network. Runs the preflight as a subprocess
against this tree and asserts OPT RECIPE VALID (exit 0).

NOTE: the preflight reads evidence/token-measurements.json, so this
test passes only after measure_tokens.py has run at least once. That
is by design — the preflight fails closed when the measurements do
not exist, rather than guessing a max_length.

Run: python -m pytest test_fit.py -q
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent


def test_fit_preflight_passes():
    proc = subprocess.run(
        [sys.executable, str(ROOT / 'fit' / 'fit_test.py'), '--root', str(ROOT)],
        capture_output=True, text=True, cwd=str(ROOT))
    assert proc.returncode == 0, f'fit preflight failed: {proc.stdout}\n{proc.stderr}'
    assert 'OPT RECIPE VALID' in proc.stdout
