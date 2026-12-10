#!/usr/bin/env python3
"""Chamberlain independent scorer — #20 API Breaking-Change, TUNED arm only.

Written from scratch for the independent verification lane. Does NOT import
eval.py. Implements the scoring contract as documented in the frozen spec
(MANIFEST-FROZEN.md / staging §1):
  * a prediction counts for its gold class only if it contains a line
    `CLASS: <one of BREAKING | NON-BREAKING | NEW-FEATURE>` (first match,
    case-insensitive); no CLASS line (or a fourth label) = unparseable =
    wrong for its gold class;
  * surface: the `SURFACE:` line must contain the gold endpoint path and
    the gold field (case-insensitive); for endpoint-level changes the field
    is "(endpoint)" and only the path is checked;
  * call-site: the `CORRECTED:` line, whitespace-normalized, must equal the
    gold corrected call exactly;
  * missing predictions count as incorrect, never dropped.
Metrics per seed + mean: accuracy, macro-F1, breaking recall, surface
accuracy, fully-correct rate, unparseable count; call-site exact-match.

Usage:
  python3 chamberlain_score.py --eval eval.jsonl \
      --predictions runs/tuned_seed617/predictions.jsonl --seed 617 \
      --out runs/tuned_seed617/score.json
  python3 chamberlain_score.py --eval eval.jsonl --mode callsite \
      --predictions runs/tuned_seed617/callsite.jsonl --seed 617 \
      --out runs/tuned_seed617/callsite_score.json
  python3 chamberlain_score.py --aggregate runs/tuned_seed61{7,8,9}/score.json \
      --out runs/tuned_aggregate.json
Stdlib only.
"""
import argparse
import json
import re
import sys
from pathlib import Path

LABELS = ["BREAKING", "NON-BREAKING", "NEW-FEATURE"]
CLASS_RE = re.compile(r"CLASS:\s*(BREAKING|NON-BREAKING|NEW-FEATURE)",
                      re.IGNORECASE)
SURFACE_RE = re.compile(r"SURFACE:\s*(.+)", re.IGNORECASE)
CORRECTED_RE = re.compile(r"CORRECTED:\s*(.+)", re.IGNORECASE | re.DOTALL)


def parse_class(text):
    m = CLASS_RE.search(text or "")
    return m.group(1).upper() if m else None


def surface_ok(text, row):
    m = SURFACE_RE.search(text or "")
    if not m:
        return False
    surface = m.group(1).strip().lower()
    path = row["endpoint"].split(" ", 1)[1].lower()
    if path not in surface:
        return False
    if row["field"] == "(endpoint)":
        return True
    return row["field"].lower() in surface


def norm_code(s):
    return " ".join((s or "").strip().split())


def score_classify(rows, preds):
    tp = {l: 0 for l in LABELS}
    fp = {l: 0 for l in LABELS}
    fn = {l: 0 for l in LABELS}
    per_class_n = {l: 0 for l in LABELS}
    per_class_correct = {l: 0 for l in LABELS}
    surface_correct = 0
    fully_correct = 0
    unparseable = 0
    for r in rows:
        gold = r["label"]
        per_class_n[gold] += 1
        pred = preds.get(r["id"])
        pred_label = parse_class(pred) if pred is not None else None
        if pred_label is None:
            unparseable += 1
            fn[gold] += 1
            continue
        if pred_label == gold:
            tp[gold] += 1
            per_class_correct[gold] += 1
        else:
            fp[pred_label] += 1
            fn[gold] += 1
        if pred is not None and surface_ok(pred, r):
            surface_correct += 1
            if pred_label == gold:
                fully_correct += 1
    n = len(rows)
    correct = sum(tp.values())
    per_class = {}
    f1s = []
    for l in LABELS:
        p = tp[l] / (tp[l] + fp[l]) if (tp[l] + fp[l]) else 0.0
        rc = tp[l] / (tp[l] + fn[l]) if (tp[l] + fn[l]) else 0.0
        f1 = 2 * p * rc / (p + rc) if (p + rc) else 0.0
        f1s.append(f1)
        per_class[l] = {
            "n": per_class_n[l], "tp": tp[l], "fp": fp[l], "fn": fn[l],
            "precision": round(p, 4), "recall": round(rc, 4),
            "f1": round(f1, 4),
            "accuracy": round(per_class_correct[l] / per_class_n[l], 4),
        }
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "correct": correct,
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_class": per_class,
        "breaking_recall": per_class["BREAKING"]["recall"],
        "non_breaking_precision": per_class["NON-BREAKING"]["precision"],
        "surface_accuracy": round(surface_correct / n, 4),
        "surface_correct": surface_correct,
        "fully_correct_rate": round(fully_correct / n, 4),
        "fully_correct": fully_correct,
        "unparseable": unparseable,
    }


def score_callsite(rows, preds):
    subset = [r for r in rows if r.get("call_site")]
    n = len(subset)
    correct = 0
    for r in subset:
        pred = preds.get(r["id"])
        m = CORRECTED_RE.search(pred or "") if pred is not None else None
        if m and norm_code(m.group(1)) == norm_code(r["corrected_call"]):
            correct += 1
    return {"n": n, "correct": correct,
            "exact_match_rate": round(correct / n, 4) if n else 0.0}


def load_preds(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out[obj["id"]] = obj.get("prediction", "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", default="classify",
                    choices=["classify", "callsite"])
    ap.add_argument("--aggregate", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.eval) if line.strip()]

    if args.aggregate:
        scores = [json.load(open(p)) for p in args.aggregate]
        keys = ["accuracy", "macro_f1", "breaking_recall",
                "non_breaking_precision", "surface_accuracy",
                "fully_correct_rate"]
        agg = {"arm": "tuned", "seeds": [s.get("seed") for s in scores],
               "n_per_seed": scores[0]["n"]}
        for k in keys:
            vals = [s[k] for s in scores]
            agg[k + "_mean"] = round(sum(vals) / len(vals), 4)
            agg[k + "_per_seed"] = vals
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(agg, open(args.out, "w"), indent=2)
        print(json.dumps(agg, indent=2))
        return 0

    if not args.predictions:
        ap.error("--predictions is required (or --aggregate)")
    preds = load_preds(args.predictions)
    if args.mode == "callsite":
        res = score_callsite(rows, preds)
    else:
        res = score_classify(rows, preds)
    res["arm"] = "tuned"
    res["seed"] = args.seed
    res["predictions_file"] = args.predictions
    res["missing_ids"] = len(rows) - len(set(preds) & {r["id"] for r in rows})
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
