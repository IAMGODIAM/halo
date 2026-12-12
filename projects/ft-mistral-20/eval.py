#!/usr/bin/env python3
"""Candidate #20 — eval harness + programmatic scorer.

Frozen metric (see MANIFEST-FROZEN.md):
  PRIMARY   classification accuracy + macro-F1 across the 3 classes
            (BREAKING / NON-BREAKING / NEW-FEATURE) on the sealed 300-item
            held-out set, base vs tuned, seeds 617-619, N=300 per seed.
  SECONDARY breaking-change recall (safety-critical side) reported
            separately from non-breaking precision; surface accuracy
            (endpoint + field named correctly); fully-correct rate
            (class AND surface right).
  MODE callsite (secondary diagnostic only, NOT part of the frozen metric):
            exact-match rate on the minimal corrected call, N=39 eval rows
            that carry a mechanical call-site pair.

Scoring contract (strict, deterministic, no LLM judge):
  * The model output must contain a line `CLASS: <one of the 3 labels>`.
    Anything else (no CLASS line, a fourth label, prose only) is
    UNPARSEABLE and counts as wrong for its gold class.
  * Surface: the `SURFACE:` line must contain the gold endpoint path and
    the gold field (case-insensitive). For endpoint-level changes the
    field is "(endpoint)" and only the path is checked.
  * Missing predictions count as incorrect, never dropped. A run is void
    if any seed's predictions file is missing rows.

Usage:
  # sanity: gold outputs must score 100% accuracy / macro-F1 1.0
  python3 eval.py --gold
  # score a predictions file (one JSON object per line):
  #   {"id": "eval-0000", "prediction": "<raw model output>"}
  python3 eval.py --predictions runs/base_seed617/predictions.jsonl \
      --arm base --seed 617 --out runs/base_seed617/score.json
  # call-site mode (secondary):
  python3 eval.py --mode callsite --predictions runs/base_seed617/callsite.jsonl \
      --arm base --seed 617 --out runs/base_seed617/callsite_score.json
  # aggregate the three seeds of one arm:
  python3 eval.py --aggregate runs/base_seed61{7,8,9}/score.json --arm base

Stdlib only. The scorer never reads train.jsonl.
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_dataset import build_prompt, gold_output  # noqa: E402
from build_dataset import build_callsite_prompt, gold_callsite_output  # noqa: E402

EVAL_PATH = HERE / "data" / "eval.jsonl"  # REPAIR 2026-12-12: filed copy pointed at HERE/eval.jsonl, which does not exist in-branch (data is under data/)
LABELS = ["BREAKING", "NON-BREAKING", "NEW-FEATURE"]

CLASS_RE = re.compile(r"CLASS:\s*(BREAKING|NON-BREAKING|NEW-FEATURE)",
                      re.IGNORECASE)
SURFACE_RE = re.compile(r"SURFACE:\s*(.+)", re.IGNORECASE)
CORRECTED_RE = re.compile(r"CORRECTED:\s*(.+)", re.IGNORECASE | re.DOTALL)


def load_eval():
    return [json.loads(line) for line in open(EVAL_PATH)]


def parse_class(prediction):
    m = CLASS_RE.search(prediction or "")
    return m.group(1).upper() if m else None


def surface_ok(prediction, gold_row):
    m = SURFACE_RE.search(prediction or "")
    if not m:
        return False
    surface = m.group(1).strip().lower()
    path = gold_row["endpoint"].split(" ", 1)[1].lower()
    if path not in surface:
        return False
    field = gold_row["field"]
    if field == "(endpoint)":
        return True
    return field.lower() in surface


def norm_code(s):
    return " ".join((s or "").strip().split())


def score_classify(rows, preds_by_id):
    tp = {l: 0 for l in LABELS}
    fp = {l: 0 for l in LABELS}
    fn = {l: 0 for l in LABELS}
    per_class_n = {l: 0 for l in LABELS}
    surface_correct = 0
    fully_correct = 0
    unparseable = 0
    per_class_correct = {l: 0 for l in LABELS}
    for r in rows:
        gold = r["label"]
        per_class_n[gold] += 1
        pred = preds_by_id.get(r["id"])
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
        per_class[l] = {"n": per_class_n[l], "tp": tp[l], "fp": fp[l],
                        "fn": fn[l], "precision": round(p, 4),
                        "recall": round(rc, 4), "f1": round(f1, 4),
                        "accuracy": round(per_class_correct[l] / per_class_n[l], 4)}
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


def score_callsite(rows, preds_by_id):
    subset = [r for r in rows if r.get("call_site")]
    n = len(subset)
    correct = 0
    for r in subset:
        pred = preds_by_id.get(r["id"])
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
    ap.add_argument("--gold", action="store_true",
                    help="score the gold outputs (sanity: must be 100%)")
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", default="classify",
                    choices=["classify", "callsite"])
    ap.add_argument("--aggregate", nargs="+", default=None,
                    help="score JSON files to aggregate (mean over seeds)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = load_eval()

    if args.aggregate:
        scores = [json.load(open(p)) for p in args.aggregate]
        keys = ["accuracy", "macro_f1", "breaking_recall",
                "non_breaking_precision", "surface_accuracy",
                "fully_correct_rate"]
        agg = {"arm": args.arm, "seeds": [s.get("seed") for s in scores],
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

    if args.gold:
        if args.mode == "callsite":
            preds = {r["id"]: gold_callsite_output(r) for r in rows}
            res = score_callsite(rows, preds)
        else:
            preds = {r["id"]: gold_output(r) for r in rows}
            res = score_classify(rows, preds)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(res, open(args.out, "w"), indent=2)
        print(json.dumps(res, indent=2))
        return 0

    if not args.predictions:
        ap.error("--predictions is required (or --gold / --aggregate)")
    preds = load_preds(args.predictions)
    if args.mode == "callsite":
        res = score_callsite(rows, preds)
    else:
        res = score_classify(rows, preds)
    res["arm"] = args.arm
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
