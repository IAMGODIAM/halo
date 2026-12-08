"""Offline-only scoring. Model verdicts are advisory and cannot execute work.

Adapted from the ft-nemotron port's bench.py (Sarah, IAMGODIAM/halo
projects/chancellor/bench.py, carried by the Nemotron port) with
attribution. The scorer (``evaluate``) and the loader are unchanged —
the same harness scores both arms, so the guardrail comparison is
apples-to-apples.

What changed for opt-nemotron
-----------------------------
* ``--compressed``: build eval prompts and train on the compressed
  prompt (``prompt_compress.COMPRESSED_PROMPT`` + compressed train
  rows) instead of the full prompt.
* ``--full-content``: the naive-Bayes baseline featurises the FULL
  user content (prompt + case), not just the case. The port's
  baseline read the case only, which would make the guardrail
  vacuous: the prompt never entered the features, so compressing it
  could not change a single prediction. With full-content features
  the compression is genuinely exercised — the prompt words are a
  constant offset per arm, and the compressed arm's offset differs.
  The port's case-only number (2/15) is recorded in
  ``evidence/offline-baseline.json`` for reference only; the
  guardrail compares the two full-content arms against the 2/15
  floor in ``evidence/frozen-metric.md``.
"""
import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path

from dataset import ROOT, PROMPT
from prompt_compress import COMPRESSED_PROMPT, compress_case, compress_eval_prompt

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


def baseline(examples, text_of=None):
    """A learned text classifier, not an LLM. Bigrams help catch order-dependent lexical features.

    ``text_of`` extracts the text to featurise from a train row.
    Default (None) is the port's behaviour: the case only (the text
    after the first blank line). Pass ``lambda row: row['prompt'][0]['content']``
    for full-content features.
    """
    if text_of is None:
        def text_of(row):
            return row['prompt'][0]['content'].split('\n\n', 1)[1]
    counts, totals, priors = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
    vocab = set()

    def features(content):
        words = re.findall(r'[a-z]+', content.lower())
        return words + [f'{x} {y}' for x, y in zip(words, words[1:])]

    for row in examples:
        user, assistant = row['prompt']
        obj = json.loads(assistant['content'])
        label = obj['decision'], obj['reason']
        feats = features(text_of(row)); vocab.update(feats)
        counts[label].update(feats); totals[label] += len(feats); priors[label] += 1

    def predict(case):
        feats = collections.Counter(w for w in features(case) if w in vocab)
        def score(label):
            return math.log(priors[label]) + sum(n * math.log((1 + counts[label][w]) / (totals[label] + len(vocab))) for w, n in feats.items())
        decision, reason = max(sorted(counts), key=score)
        return {'decision': decision, 'reason': reason}
    return predict


def eval_prompt(case, compressed=False):
    """The full user content the judge sees for one eval case."""
    return compress_eval_prompt(case) if compressed else f'{PROMPT}\n\n{case}'


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--predictions', type=Path)
    cli.add_argument('--export-prompts', type=Path)
    cli.add_argument('--compressed', action='store_true',
                     help='use the compressed prompt (opt arm)')
    cli.add_argument('--full-content', action='store_true',
                     help='baseline featurises prompt + case, not case only')
    cli.add_argument('--train-file', type=Path, default=ROOT / 'data/train.jsonl')
    cli.add_argument('--eval-file', type=Path, default=ROOT / 'data/eval.jsonl')
    cli.add_argument('--out', type=Path, help='write the result JSON here as well as stdout')
    args = cli.parse_args()
    path = args.eval_file
    cases = load(path)
    if args.export_prompts:
        args.export_prompts.write_text(''.join(json.dumps({'id': r['id'], 'prompt': eval_prompt(r['case'], args.compressed)})+'\n' for r in cases))
        return
    train = args.train_file
    if args.compressed and train.name == 'train.jsonl':
        # The compressed arm trains on the compressed rows.
        from dataset import compressed_rows
        train_rows = compressed_rows(load(train))
    else:
        train_rows = load(train)
    if args.full_content:
        learned = baseline(train_rows, text_of=lambda row: row['prompt'][0]['content'])
        predict_text = lambda case: eval_prompt(case, args.compressed)
    else:
        learned = baseline(train_rows)
        predict_text = lambda case: case
    predictions = load(args.predictions) if args.predictions else [dict(id=r['id'], **learned(predict_text(r['case']))) for r in cases]
    result = {'source': 'external_predictions' if args.predictions else 'local_laplace_naive_bayes',
              'arm': 'compressed' if args.compressed else 'full',
              'features': 'full user content (prompt + case)' if args.full_content else 'case only (port behaviour)',
              'eval_sha256': digest(path), 'train_sha256': None if args.predictions else digest(train),
              'metrics': evaluate(cases, predictions)}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
