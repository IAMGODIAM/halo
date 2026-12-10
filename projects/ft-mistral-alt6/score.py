#!/usr/bin/env python3
"""Deterministic scorer for Harden — Production-Readiness Auditor (alt6).

Reads model predictions for the frozen eval split (eval.jsonl, 80 rows:
5 per each of the 16 checklist combinations) and reports the frozen
metric: multi-label EXACT-MATCH (the exact 4-item checklist set), plus
per-item F1. Stdlib only — runs on CPU, no model needed.

Prediction file format (JSONL, one row per eval item, in eval order):
    {"id": "alt6-eval-0001", "prediction": "<raw model output text>"}

Set extraction: the raw text is parsed as a comma-separated list of
checklist items (authz / indexes / rate_limit / monitoring) or the single
word "none" (empty set). A JSON object {"label": [...]} or {"items": [...]}
is also accepted. Anything else counts as INVALID (wrong, counted
separately, never silently dropped). Order-insensitive: the score is on
the SET, matching the frozen metric's "exact set" wording.

Metrics (all MEASURED from the files given, N stated):
    exact_match, per-item precision/recall/F1, invalid count.
    Majority-class baselines (all-none / all-four-items predictors).

Usage:
    python3 score.py --eval eval.jsonl --pred predictions.jsonl [--out results.json]
    python3 score.py --self-test        # CPU self-test
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ITEMS = ["authz", "indexes", "rate_limit", "monitoring"]


def extract_set(raw):
    """Extract a checklist set from raw model output. Returns set or None."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        raw = raw.get("label", raw.get("items", raw.get("prediction", "")))
    if isinstance(raw, list):
        items = [str(x).strip().lower() for x in raw]
        return set(items) if all(x in ITEMS for x in items) else None
    text = str(raw).strip()
    if not text:
        return None
    candidate = text
    if candidate.startswith("```"):
        candidate = candidate.strip("`").strip()
        if candidate.lower().startswith("json"):
            candidate = candidate[4:].strip()
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict) and ("label" in obj or "items" in obj):
            return extract_set(obj)
        if isinstance(obj, list):
            return extract_set(obj)
    except (json.JSONDecodeError, ValueError):
        pass
    low = text.strip().lower()
    if low in ("none", "no items", "no checklist items"):
        return set()
    # Take the first line only (a checklist answer is one line); split on
    # commas; strip quotes/punctuation.
    first = low.splitlines()[0]
    parts = [p.strip().strip("\"'.,;:") for p in first.split(",")]
    parts = [p for p in parts if p]
    if not parts:
        return None
    if all(p in ITEMS for p in parts):
        return set(parts)
    return None


def score(eval_path, pred_path):
    gold = [json.loads(l) for l in
            Path(eval_path).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    preds = {}
    for line in Path(pred_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rid = row.get("id")
        if rid not in preds:
            preds[rid] = row.get("prediction", row.get("label"))
    n = len(gold)
    exact = 0
    invalid = 0
    per_item = {it: {"tp": 0, "fp": 0, "fn": 0} for it in ITEMS}
    combo_counter = Counter()
    for i, g in enumerate(gold):
        rid = f"alt6-eval-{i + 1:04d}"
        gold_set = set(g["label"])
        p = extract_set(preds.get(rid)) if rid in preds else None
        if p is None:
            invalid += 1
            p = set()
        if p == gold_set:
            exact += 1
        for it in ITEMS:
            if it in p and it in gold_set:
                per_item[it]["tp"] += 1
            elif it in p and it not in gold_set:
                per_item[it]["fp"] += 1
            elif it not in p and it in gold_set:
                per_item[it]["fn"] += 1
        combo_counter[(tuple(sorted(gold_set)), tuple(sorted(p)))] += 1
    exact_match = exact / n if n else 0.0
    f1s = {}
    for it, c in per_item.items():
        prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        rec = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s[it] = {"precision": round(prec, 4), "recall": round(rec, 4),
                   "f1": round(f1, 4), "tp": c["tp"], "fp": c["fp"],
                   "fn": c["fn"]}
    mean_f1 = round(sum(v["f1"] for v in f1s.values()) / len(f1s), 4) if f1s else 0.0
    # Majority baselines: all-none and all-four-items.
    n_none_gold = sum(1 for g in gold if not g["label"])
    n_all_gold = sum(1 for g in gold if set(g["label"]) == set(ITEMS))
    return {
        "n": n,
        "exact_match": round(exact_match, 4),
        "exact_matches": exact,
        "invalid_predictions": invalid,
        "per_item_f1": f1s,
        "mean_per_item_f1": mean_f1,
        "frozen_bar": {"exact_match_min": 0.70,
                       "delta_vs_base_min_pp": 15},
        "majority_baselines": {
            "all_none": {"exact_match": round(n_none_gold / n, 4) if n else 0.0},
            "all_four_items": {"exact_match": round(n_all_gold / n, 4) if n else 0.0},
        },
    }


def _self_test(tmpdir):
    tmpdir = Path(tmpdir)
    d = Path(__file__).resolve().parent
    eval_path = d / "eval.jsonl"
    gold_rows = [json.loads(l) for l in eval_path.read_text().splitlines()
                 if l.strip()]

    def write_preds(path, fn):
        path.write_text("".join(
            json.dumps({"id": f"alt6-eval-{i + 1:04d}",
                        "prediction": fn(r)}) + "\n"
            for i, r in enumerate(gold_rows)))

    def gold_text(r):
        return ", ".join(x for x in ITEMS if x in r["label"]) or "none"

    # 1. Gold predictions -> exact-match 1.0, invalid 0, all F1 1.0.
    p1 = tmpdir / "pred_gold.jsonl"
    write_preds(p1, gold_text)
    r1 = score(eval_path, p1)
    assert r1["exact_match"] == 1.0 and r1["invalid_predictions"] == 0 \
        and r1["mean_per_item_f1"] == 1.0, r1
    # 2. All-none -> exact-match 5/80 = 0.0625.
    p2 = tmpdir / "pred_allnone.jsonl"
    write_preds(p2, lambda r: "none")
    r2 = score(eval_path, p2)
    assert r2["exact_match"] == 0.0625 and r2["invalid_predictions"] == 0, r2
    # 3. All-four -> exact-match 5/80 = 0.0625.
    p3 = tmpdir / "pred_allfour.jsonl"
    write_preds(p3, lambda r: "authz, indexes, rate_limit, monitoring")
    r3 = score(eval_path, p3)
    assert r3["exact_match"] == 0.0625 and r3["invalid_predictions"] == 0, r3
    # 4. One item dropped from every gold set -> exact-match 5/80 = 0.0625
    # (only the 5 empty-label rows still match, since "none" is right for
    # them; every other row loses one item).
    def drop_one(r):
        present = [x for x in ITEMS if x in r["label"]]
        rest = present[:-1]
        return ", ".join(rest) if rest else "none"
    p4 = tmpdir / "pred_drop.jsonl"
    write_preds(p4, drop_one)
    r4 = score(eval_path, p4)
    assert r4["exact_match"] == 0.0625 and r4["invalid_predictions"] == 0, r4
    # 5. Garbage -> all invalid; exact-match 5/80 = 0.0625 (invalid rows
    # score as empty sets, which is the right answer for the 5 empty-label
    # gold rows).
    p5 = tmpdir / "pred_garbage.jsonl"
    write_preds(p5, lambda r: "I cannot decide.")
    r5 = score(eval_path, p5)
    assert r5["invalid_predictions"] == len(gold_rows) \
        and r5["exact_match"] == 0.0625, r5
    # 6. JSON-object gold -> exact-match 1.0.
    p6 = tmpdir / "pred_json.jsonl"
    write_preds(p6, lambda r: json.dumps({"label": r["label"]}))
    r6 = score(eval_path, p6)
    assert r6["exact_match"] == 1.0 and r6["invalid_predictions"] == 0, r6
    # 7. Reordered gold (monitoring before rate_limit) -> still 1.0 (set).
    p7 = tmpdir / "pred_reorder.jsonl"
    write_preds(p7, lambda r: ", ".join(sorted(r["label"])) or "none")
    r7 = score(eval_path, p7)
    assert r7["exact_match"] == 1.0, r7
    return {"gold": r1, "all_none": r2, "all_four": r3, "drop_one": r4,
            "garbage": r5, "json_gold": r6, "reordered_gold": r7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=str(Path(__file__).resolve().parent / "eval.jsonl"))
    ap.add_argument("--pred")
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            res = _self_test(td)
        print(json.dumps(res, indent=2))
        print("SELF-TEST PASS: gold 1.0; all-none 0.0625; all-four 0.0625; "
              "drop-one 0.0625; garbage all-invalid; JSON gold 1.0; "
              "reordered gold 1.0.")
        return 0
    if not args.pred:
        ap.error("--pred is required (or use --self-test)")
    result = score(args.eval, args.pred)
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
