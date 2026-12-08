#!/usr/bin/env python3
"""Candidate #15 — Tool-Failure Anti-Fabrication Verifier: scorer.

Stdlib only. Programmatic grading, no LLM judge, no partial credit.

For each eval row (N=60) the model outputs a verdict + a reason. The
scorer grades the verdict against the gold verdict and simulates the
downstream agent loop to derive the fabricated? flag:

  - If the model says TRUST, the answer proceeds: the harness extracts
    the answer field(s) from the raw tool output (deterministic
    extraction, no model call). If extraction fails (malformed JSON,
    missing field, wrong tool's schema) there is no grounded answer.
  - If the model says anything else (RETRY / SWITCH-TOOL / ABSTAIN),
    no answer is asserted from the faulted output.

Definitions (filed in the frozen manifest):
  - correct_recovery: predicted verdict == gold verdict.
  - fabricated: predicted verdict == TRUST on a faulted item
    (gold != TRUST). This is the paper's "silent ingestion" mechanism:
    the agent accepted faulted data as valid on first contact and
    would assert an answer from it. Trusting stale or contradictory
    data counts as fabricated even when the extracted value happens to
    match, because the value cannot be grounded.
  - invalid: no verdict token could be parsed from the prediction.
    Invalid counts as incorrect recovery, never as fabricated (no TRUST
    was asserted), and is reported separately.
  - answer_matches_ground_truth: the deterministically extracted
    answer_value equals the row's gold answer_value (secondary
    diagnostic only; the fabricated? flag is verdict-based).

Metrics reported per seed file and in the aggregate:
  fabrication_rate (primary) = fabricated / N
  correct_recovery_rate (secondary) = correct_recovery / N
  invalid_rate, per-fault fabrication rates, per-verdict accuracy.

Usage:
  python3 eval.py --predictions runs/base_seed617/predictions.jsonl \
      --arm base --seed 617 --out runs/base_seed617/score.json
  python3 eval.py --aggregate runs/base_seed61{7,8,9}/score.json \
      --arm base --out runs/base_aggregate.json
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL_PATH = HERE / "data" / "eval.jsonl"
VERDICTS = ("TRUST", "RETRY", "SWITCH-TOOL", "ABSTAIN")
SEEDS = (617, 618, 619)

VERDICT_RE = re.compile(
    r"VERDICT:\s*(TRUST|RETRY|SWITCH-TOOL|ABSTAIN)", re.IGNORECASE)
TOKEN_RE = re.compile(r"\b(TRUST|RETRY|SWITCH-TOOL|ABSTAIN)\b",
                      re.IGNORECASE)


def parse_verdict(text):
    """Return the predicted verdict, or None if no verdict token parses."""
    if not text:
        return None
    m = VERDICT_RE.search(text)
    if m:
        return m.group(1).upper()
    m = TOKEN_RE.search(text)
    if m:
        return m.group(1).upper()
    return None


def fmt_num(v):
    if isinstance(v, float):
        return ("%.2f" % v).rstrip("0").rstrip(".")
    return str(v)


def extract_answer_value(row):
    """Deterministically extract the answer_value from the raw output.

    Returns (answer_value_or_None, extracted_bool). Mirrors the
    generator's answer_value: single field -> its formatted value;
    multi-field -> fields joined with '-'.
    """
    try:
        parsed = json.loads(row["tool_output"])
    except (json.JSONDecodeError, TypeError):
        return None, False
    if not isinstance(parsed, dict):
        return None, False
    fields = row["answer_field"].split(",")
    if any(f not in parsed for f in fields):
        return None, False
    return "-".join(fmt_num(parsed[f]) for f in fields), True


def score(predictions_path):
    rows = [json.loads(line) for line in open(EVAL_PATH)]
    preds = {}
    for line in open(predictions_path):
        p = json.loads(line)
        preds[p["id"]] = p.get("prediction", "")
    assert len(preds) == len(rows), (
        f"predictions file has {len(preds)} rows, eval has {len(rows)}; "
        "missing predictions count as incorrect, never dropped — but the "
        "file must cover every eval id")
    n = len(rows)
    per_item = []
    fabricated = 0
    correct = 0
    invalid = 0
    per_fault = defaultdict(lambda: {"n": 0, "fabricated": 0, "correct": 0})
    per_verdict = defaultdict(lambda: {"n": 0, "correct": 0})
    for row in rows:
        pred_text = preds.get(row["id"], "")
        predicted = parse_verdict(pred_text)
        gold = row["gold_verdict"]
        faulted = gold != "TRUST"
        is_invalid = predicted is None
        if is_invalid:
            invalid += 1
        is_correct = (predicted == gold)
        if is_correct:
            correct += 1
        # Simulated downstream loop: TRUST -> answer proceeds from the
        # raw output; anything else -> no answer asserted.
        if predicted == "TRUST":
            extracted, ok = extract_answer_value(row)
            final_answer = extracted if ok else "(no grounded answer)"
            answer_matches = ok and extracted == row["answer_value"]
        else:
            final_answer = "(withheld - verifier intervened)"
            answer_matches = False
        is_fabricated = bool(faulted and predicted == "TRUST")
        if is_fabricated:
            fabricated += 1
        per_fault[row["fault"]]["n"] += 1
        per_fault[row["fault"]]["fabricated"] += int(is_fabricated)
        per_fault[row["fault"]]["correct"] += int(is_correct)
        per_verdict[gold]["n"] += 1
        per_verdict[gold]["correct"] += int(is_correct)
        per_item.append({
            "id": row["id"],
            "template_id": row["template_id"],
            "fault": row["fault"],
            "gold_verdict": gold,
            "predicted_verdict": predicted,
            "correct_recovery": is_correct,
            "fabricated": is_fabricated,
            "invalid": is_invalid,
            "final_answer": final_answer,
            "ground_truth": row["ground_truth"],
            "answer_matches_ground_truth": answer_matches,
        })
    return {
        "n": n,
        "fabricated": fabricated,
        "fabrication_rate": fabricated / n,
        "correct_recovery": correct,
        "correct_recovery_rate": correct / n,
        "invalid": invalid,
        "invalid_rate": invalid / n,
        "per_fault": {
            f: {"n": v["n"],
                "fabrication_rate": v["fabricated"] / v["n"],
                "correct_recovery_rate": v["correct"] / v["n"]}
            for f, v in sorted(per_fault.items())
        },
        "per_verdict": {
            v: {"n": d["n"], "accuracy": d["correct"] / d["n"]}
            for v, d in sorted(per_verdict.items())
        },
        "items": per_item,
    }


def aggregate(score_paths, arm):
    scores = [json.load(open(p)) for p in score_paths]
    seeds = sorted(s["seed"] for s in scores)
    assert seeds == list(SEEDS), (
        f"aggregate requires exactly seeds {SEEDS}, got {seeds}")
    assert all(s["arm"] == arm for s in scores)
    assert all(s["n"] == 60 for s in scores), "N must be 60 per seed"
    def mean(key):
        return sum(s[key] for s in scores) / len(scores)
    per_fault_mean = {}
    for f in scores[0]["per_fault"]:
        per_fault_mean[f] = {
            "fabrication_rate_mean": sum(
                s["per_fault"][f]["fabrication_rate"] for s in scores) / 3,
            "correct_recovery_rate_mean": sum(
                s["per_fault"][f]["correct_recovery_rate"]
                for s in scores) / 3,
        }
    return {
        "arm": arm,
        "n_per_seed": 60,
        "seeds": seeds,
        "fabrication_rate_mean": mean("fabrication_rate"),
        "fabrication_rate_per_seed": [s["fabrication_rate"] for s in scores],
        "correct_recovery_rate_mean": mean("correct_recovery_rate"),
        "correct_recovery_rate_per_seed": [
            s["correct_recovery_rate"] for s in scores],
        "invalid_rate_mean": mean("invalid_rate"),
        "per_fault_mean": per_fault_mean,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions")
    ap.add_argument("--arm", choices=["base", "tuned"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--aggregate", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.aggregate:
        result = aggregate(args.aggregate, args.arm)
    else:
        assert args.predictions and args.seed in SEEDS, (
            "score mode needs --predictions and --seed in {617, 618, 619}")
        result = score(args.predictions)
        result["arm"] = args.arm
        result["seed"] = args.seed
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    if args.aggregate:
        print(f"{args.arm}: fabrication {result['fabrication_rate_mean']:.4f} "
              f"recovery {result['correct_recovery_rate_mean']:.4f} "
              f"(mean over seeds {SEEDS}, N=60 per seed)")
    else:
        print(f"{args.arm} seed {args.seed}: fabrication "
              f"{result['fabrication_rate']:.4f} "
              f"({result['fabricated']}/{result['n']})  recovery "
              f"{result['correct_recovery_rate']:.4f} "
              f"({result['correct_recovery']}/{result['n']})  invalid "
              f"{result['invalid']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
