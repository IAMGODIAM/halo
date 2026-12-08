#!/usr/bin/env python3
"""Candidate #13 — eval harness + programmatic scorer.

Frozen metric (see MANIFEST-FROZEN.md):
  PRIMARY   fully-correct rate = valid JSON AND exact-match field values,
            on the sealed 500-item held-out set, base vs tuned, seeds 617-619.
  SECONDARY parse-valid rate = share of outputs that parse as JSON.
  Report accept/reject sides separately: per-task-family fully-correct and
  parse-valid rates, base vs tuned, per seed and mean over seeds.

Scoring contract (strict, by design — the task IS the contract):
  * The model output must parse with json.loads after stripping surrounding
    whitespace. Code fences, prose, or trailing explanation -> INVALID.
  * Fully correct = parsed output deep-equals the gold JSON object exactly
    (all fields, including nulls for absent entities; tool + all arguments).
  * No partial credit, no fuzzy matching, no LLM judge. Deterministic.

Usage:
  # sanity: gold outputs must score 100%
  python3 eval.py --gold
  # score a predictions file (one JSON object per line):
  #   {"id": "eval-0000", "prediction": "<raw model output>"}
  python3 eval.py --predictions runs/base_seed617/predictions.jsonl \
      --arm base --seed 617 --out runs/base_seed617/score.json
  # aggregate the three seeds of one arm:
  python3 eval.py --aggregate runs/base_seed61{7,8,9}/score.json --arm base

Stdlib only. The scorer never reads data/train.jsonl.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL_PATH = HERE / "data" / "eval.jsonl"
TASKS = ["classify", "entities", "toolcall"]


def load_eval():
    return [json.loads(line) for line in open(EVAL_PATH)]


def parse_output(raw):
    """Strict parse: strip whitespace only. Fences/prose -> invalid."""
    if not isinstance(raw, str):
        return None, False
    try:
        return json.loads(raw.strip()), True
    except Exception:
        return None, False


def score_rows(gold_rows, predictions):
    """predictions: dict id -> raw output string. Returns per-row results."""
    results = []
    for row in gold_rows:
        raw = predictions.get(row["id"])
        parsed, valid = parse_output(raw) if raw is not None else (None, False)
        correct = bool(valid and parsed == row["output"])
        results.append({
            "id": row["id"],
            "task": row["task"],
            "valid": valid,
            "correct": correct,
            "prediction": raw,
        })
    return results


def summarise(results):
    by_task = {}
    for task in TASKS:
        sub = [r for r in results if r["task"] == task]
        if not sub:
            continue
        by_task[task] = {
            "n": len(sub),
            "fully_correct": sum(r["correct"] for r in sub),
            "fully_correct_rate": sum(r["correct"] for r in sub) / len(sub),
            "parse_valid": sum(r["valid"] for r in sub),
            "parse_valid_rate": sum(r["valid"] for r in sub) / len(sub),
        }
    return {
        "n": len(results),
        "fully_correct": sum(r["correct"] for r in results),
        "fully_correct_rate": (sum(r["correct"] for r in results) / len(results)
                               if results else 0.0),
        "parse_valid": sum(r["valid"] for r in results),
        "parse_valid_rate": (sum(r["valid"] for r in results) / len(results)
                             if results else 0.0),
        "by_task": by_task,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", help="predictions JSONL to score")
    ap.add_argument("--gold", action="store_true",
                    help="self-test: score gold outputs (expect 100%)")
    ap.add_argument("--arm", choices=["base", "tuned"], default="tuned")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", help="write score JSON here")
    ap.add_argument("--aggregate", nargs="+",
                    help="aggregate per-seed score JSONs into one summary")
    args = ap.parse_args()

    if args.aggregate:
        scores = [json.loads(Path(p).read_text()) for p in args.aggregate]
        arms = {s["arm"] for s in scores}
        seeds = sorted(s["seed"] for s in scores)
        assert len(arms) == 1, f"aggregate mixes arms: {arms}"
        assert len(scores) == 3 and seeds == [617, 618, 619], \
            f"aggregate needs seeds 617-619, got {seeds}"
        rates = [s["summary"]["fully_correct_rate"] for s in scores]
        parse = [s["summary"]["parse_valid_rate"] for s in scores]
        agg = {
            "arm": scores[0]["arm"],
            "seeds": seeds,
            "n_per_seed": scores[0]["summary"]["n"],
            "fully_correct_rate_mean": sum(rates) / 3,
            "fully_correct_rate_per_seed": dict(zip(seeds, rates)),
            "parse_valid_rate_mean": sum(parse) / 3,
            "parse_valid_rate_per_seed": dict(zip(seeds, parse)),
            "by_task_mean": {
                t: sum(s["summary"]["by_task"][t]["fully_correct_rate"]
                       for s in scores) / 3
                for t in TASKS
            },
        }
        print(json.dumps(agg, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(agg, indent=2) + "\n")
        return 0

    gold_rows = load_eval()
    if args.gold:
        preds = {r["id"]: json.dumps(r["output"]) for r in gold_rows}
        arm, seed = "gold-self-test", None
    else:
        if not args.predictions:
            print("need --predictions or --gold", file=sys.stderr)
            return 2
        preds = {}
        for line in open(args.predictions):
            rec = json.loads(line)
            raw = rec.get("prediction", rec.get("raw_output",
                                                rec.get("output")))
            preds[rec["id"]] = raw if isinstance(raw, str) else json.dumps(raw)
        arm, seed = args.arm, args.seed

    results = score_rows(gold_rows, preds)
    missing = [r["id"] for r in results if r["prediction"] is None]
    summary = summarise(results)
    report = {
        "arm": arm, "seed": seed, "eval_file": str(EVAL_PATH),
        "n_eval": len(gold_rows),
        "missing_predictions": missing,
        "summary": summary,
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    if missing:
        print(f"WARNING: {len(missing)} eval ids have no prediction "
              f"(counted incorrect)", file=sys.stderr)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
