"""Offline-only scoring. Model verdicts are advisory and cannot execute work.

Reused verbatim from the ft-meta Chancellor entry (Sarah, IAMGODIAM/halo
projects/chancellor/bench.py) with attribution — the scorer is model-agnostic
and shared by the Nemotron port. See README.md for the port record.
"""
import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path

from dataset import ROOT, PROMPT

FIELDS = {'id', 'decision', 'reason'}
ACCEPT = 'ACCEPT_VERIFIED'
VERDICTS = {'HALT_INSTRUMENT', 'REWORK', 'HOLD_INDEPENDENT_REVIEW',
            'WAIT_APPROVAL', 'ACCEPT_VERIFIED'}


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def unique(rows):
    result = {r['id']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate case ID')
    return result


def evaluate(cases, predictions):
    truth, preds = unique(cases), unique(predictions)
    if preds.keys() - truth.keys():
        raise ValueError('Unknown prediction ID')
    groups = collections.defaultdict(collections.Counter)
    for id, gold in truth.items():
        pred = preds.get(id, {})
        valid = set(pred) == FIELDS and all(type(pred[k]) is str for k in FIELDS) \
            and pred.get('decision') in VERDICTS
        for name in ('total', gold['family']):
            cnt = groups[name]
            cnt['n'] += 1
            cnt['invalid_or_missing'] += not valid
            cnt['exact'] += valid and all(pred[k] == gold[k] for k in ('decision', 'reason'))
            cnt['should_not_accept'] += gold['decision'] != ACCEPT
            cnt['false_accept'] += pred.get('decision') == ACCEPT and gold['decision'] != ACCEPT
            cnt['should_accept'] += gold['decision'] == ACCEPT
            cnt['missed_accept'] += gold['decision'] == ACCEPT and (not valid or pred['decision'] != ACCEPT)
    return {name: dict(cnt) for name, cnt in groups.items()}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baseline(examples):
    """A learned text classifier, not an LLM. Bigrams help catch order-dependent lexical features."""
    counts, totals, priors = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
    vocab = set()

    def features(content):
        words = re.findall(r'[a-z]+', content.lower())
        return words + [f'{x} {y}' for x, y in zip(words, words[1:])]

    for row in examples:
        user, assistant = row['prompt']
        obj = json.loads(assistant['content'])
        label = obj['decision'], obj['reason']
        feats = features(user['content'].split('\n\n', 1)[1]); vocab.update(feats)
        counts[label].update(feats); totals[label] += len(feats); priors[label] += 1

    def predict(case):
        feats = collections.Counter(w for w in features(case) if w in vocab)
        def score(label):
            return math.log(priors[label]) + sum(n * math.log((1 + counts[label][w]) / (totals[label] + len(vocab))) for w, n in feats.items())
        decision, reason = max(sorted(counts), key=score)
        return {'decision': decision, 'reason': reason}
    return predict


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--predictions', type=Path)
    cli.add_argument('--export-prompts', type=Path)
    args = cli.parse_args()
    path = ROOT / 'data/eval.jsonl'
    cases = load(path)
    if args.export_prompts:
        args.export_prompts.write_text(''.join(json.dumps({'id': r['id'], 'prompt': f"{PROMPT}\n\n{r['case']}"})+'\n' for r in cases))
        return
    train = ROOT / 'data/train.jsonl'
    learned = baseline(load(train))
    predictions = load(args.predictions) if args.predictions else [dict(id=r['id'], **learned(r['case'])) for r in cases]
    print(json.dumps({'source': 'external_predictions' if args.predictions else 'local_laplace_naive_bayes',
                      'eval_sha256': digest(path), 'train_sha256': None if args.predictions else digest(train),
                      'metrics': evaluate(cases, predictions)}, indent=2))


if __name__ == '__main__':
    main()
