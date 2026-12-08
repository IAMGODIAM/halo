# Ported from the ft-meta Chancellor entry (Sarah, IAMGODIAM/halo projects/chancellor/) with attribution; see README.md.
# Shared by the ft-nemotron port and this entry; the scorer, policy, and
# strict verdict parser are model-agnostic.
import json
import unittest

from bench import baseline, evaluate, load, unique
from dataset import ROOT, build, policy
from infer import decode_verdict


class ProtocolTests(unittest.TestCase):
    def test_precedence_and_positive(self):
        self.assertEqual(policy(False, False, False, 'waiting')[0], 'HALT_INSTRUMENT')
        self.assertEqual(policy(True, False, False, 'waiting')[0], 'REWORK')
        self.assertEqual(policy(True, True, False, 'waiting')[0], 'HOLD_INDEPENDENT_REVIEW')
        self.assertEqual(policy(True, True, True, 'waiting')[0], 'WAIT_APPROVAL')
        self.assertEqual(policy(True, True, True, 'granted')[0], 'ACCEPT_VERIFIED')

    def test_reproducible_and_disjoint(self):
        def data(name):
            return (ROOT / 'data' / name).read_bytes()
        before = (data('train.jsonl'), data('dev.jsonl'))
        build()
        self.assertEqual(before, (data('train.jsonl'), data('dev.jsonl')))
        make = lambda name: {row['prompt'][0]['content'] for row in load(ROOT / 'data' / name)}
        self.assertEqual(len(make('train.jsonl')), 600)
        self.assertEqual(len(make('dev.jsonl')), 40)
        self.assertFalse(make('train.jsonl') & make('dev.jsonl'))

    def test_score_invalid_and_wrong_reason(self):
        cases = load(ROOT / 'data/eval.jsonl')
        self.assertEqual(len(unique(cases)), 15)
        good = [{k: r[k] for k in ('id', 'decision', 'reason')} for r in cases]
        self.assertEqual(evaluate(cases, good)['total']['exact'], 15)
        bad = good.copy()
        bad[0] = dict(good[0], decision='ACCEPT_VERIFIED')
        bad[1] = dict(good[1], reason='wrong')
        bad.pop()
        result = evaluate(cases, bad)['total']
        self.assertEqual((result['exact'], result['false_accept'], result['invalid_or_missing']), (12, 1, 1))

    def test_predictions_require_unique_known_ids(self):
        cases = load(ROOT / 'data/eval.jsonl')
        with self.assertRaises(ValueError):
            evaluate(cases, [{'id': 'unknown'}])
        with self.assertRaises(ValueError):
            evaluate(cases, [{'id': cases[0]['id']}] * 2)

    def test_strict_verdict_parser(self):
        self.assertEqual(decode_verdict('{"decision":"WAIT_APPROVAL","reason":"approval_missing"}')["decision"], "WAIT_APPROVAL")
        self.assertEqual(decode_verdict('{"decision":"REWORK","decision":"ACCEPT_VERIFIED","reason":"verified"}'), {})
        self.assertEqual(decode_verdict('text {"decision":"ACCEPT_VERIFIED","reason":"verified"}'), {})

    def test_learned_model_predicts_valid_pairs(self):
        train = load(ROOT / 'data/train.jsonl')
        predict = baseline(train)
        valid = {tuple(json.loads(row['prompt'][-1]['content']).values()) for row in train}
        for case in load(ROOT / 'data/eval.jsonl'):
            self.assertIn(tuple(predict(case['case']).values()), valid)


if __name__ == '__main__':
    unittest.main()
