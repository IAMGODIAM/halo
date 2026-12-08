"""CPU guardrail: the naive-Bayes baseline must not degrade on compression.

Trains bench.py's Laplace naive-Bayes baseline on the FULL train rows
and on the COMPRESSED train rows, scores each on the 15-case eval
with the shared scorer, and writes evidence/offline-baseline.json
with both arms. The frozen guardrail (evidence/frozen-metric.md) is:

* full-prompt arm exact-match: 2/15 (the published offline baseline,
  recomputed here).
* compressed-prompt arm exact-match: must be >= 2/15.

The guardrail covers ONLY the user-turn compression: the baseline
never sees the system prompt, so the system-prompt change in the
lean arm has no CPU guardrail and its judge-quality impact is
unmeasured (see frozen-metric.md).

Usage: python guardrail.py [--out evidence/offline-baseline.json]
Exit 0 = guardrail passed on both arms; 2 = compressed arm degraded
below the floor.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench import baseline, digest, evaluate, load  # noqa: E402
from dataset import ROOT  # noqa: E402
from prompt_compress import compress_rows  # noqa: E402
from receipts import append_receipt  # noqa: E402

FLOOR_EXACT = 2


def run_arm(train_rows, cases):
    learned = baseline(train_rows)
    predictions = [dict(id=r['id'], **learned(r['case'])) for r in cases]
    return evaluate(cases, predictions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT / 'evidence' / 'offline-baseline.json')
    args = p.parse_args()
    train = load(ROOT / 'data' / 'train.jsonl')
    cases = load(ROOT / 'data' / 'eval.jsonl')
    compressed, n_changed = compress_rows(train)
    full_metrics = run_arm(train, cases)
    comp_metrics = run_arm(compressed, cases)
    full_exact = full_metrics['total']['exact']
    comp_exact = comp_metrics['total']['exact']
    passed = comp_exact >= FLOOR_EXACT
    out = {
        'source': 'local_laplace_naive_bayes',
        'eval_sha256': digest(ROOT / 'data' / 'eval.jsonl'),
        'train_sha256': digest(ROOT / 'data' / 'train.jsonl'),
        'train_rows_compressed': n_changed,
        'guardrail': {
            'floor_exact': FLOOR_EXACT,
            'full_exact': full_exact,
            'compressed_exact': comp_exact,
            'passed': passed,
            'note': ('Guardrail covers the user-turn compression only; '
                     'the baseline never sees the system prompt, so the '
                     'lean arm (minimal system prompt) has no CPU guardrail.'),
        },
        'arms': {
            'full': full_metrics,
            'compressed': comp_metrics,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + '\n')
    append_receipt(
        ROOT / 'evidence' / 'receipts.jsonl',
        did='did:e5key:shalom', scope='halo.entry.opt-mistral',
        action='guardrail.baseline',
        rationale=(f"naive-Bayes eval exact-match full {full_exact}/15, "
                   f"compressed {comp_exact}/15, floor {FLOOR_EXACT}/15, "
                   f"passed={passed}"),
        parent_provenance='evidence/offline-baseline.json')
    print(f"full exact: {full_exact}/15, compressed exact: {comp_exact}/15, "
          f"floor: {FLOOR_EXACT}/15, passed: {passed}")
    print(f'wrote {args.out} + receipt')
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
