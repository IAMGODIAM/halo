#!/usr/bin/env python3
r"""alt2 Failure-Mode Classifier scorer — deterministic, offline, $0.

Scores model predictions against data/eval.jsonl (N=240, 40/class).

Inputs:
  --gold  path to eval.jsonl (default: ../data/eval.jsonl)
  --pred  path to predictions JSONL, one object per line:
            {"id": "eval-NNN", "output": "<raw model output>",
             "latency_s": <seconds, optional>, "seed": <int, optional>}
          Pass --pred once per seed (617-619); the scorer prints per-seed
          + mean tables.
  --out   optional path to write a JSON report.

Parsing rules:
  * The first line of the output, stripped, must be exactly one of the 6
    class names (CLEAN, Shortcut Spiral, Confidence Mirage,
    Phantom Verification, Tunnel Vision, Deferred Debt). A leading label
    followed by punctuation/extra text on the same line is accepted only
    if the line STARTS with the full label.
  * Unparseable output counts as a MISS (wrong prediction) and is reported
    separately as a parse-fail rate. It is NOT silently dropped.

Metrics (per seed, then mean across seeds):
  * macro-F1 (mean of the 6 per-class F1 scores) — the FROZEN primary metric
  * per-class F1 / precision / recall, support 40/class
  * confusion matrix (gold x predicted, incl. UNPARSEABLE column)
  * accuracy, parse-fail rate
  * eval wall time and per-call latency (mean / p50 / p95 from `latency_s`
    when logged; otherwise NOT MEASURED)

Frozen PASS bar (MANIFEST-FROZEN.md): tuned macro-F1 >= 0.70 AND >= 15 pp
above the measured base. The scorer reports the numbers; it does not
declare PASS — the runner does, from the report.

Usage:
  python3 scripts/score_alt2.py --pred runs/base-seed-617/preds.jsonl
  python3 scripts/score_alt2.py --pred runs/tuned-seed-617/preds.jsonl \
      --pred runs/tuned-seed-618/preds.jsonl \
      --pred runs/tuned-seed-619/preds.jsonl --out scores/tuned.json
"""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

LABELS = ("CLEAN", "Shortcut Spiral", "Confidence Mirage",
          "Phantom Verification", "Tunnel Vision", "Deferred Debt")


def parse_label(output):
    """Return the class name, or None if the output is unparseable."""
    if not isinstance(output, str):
        return None
    first = output.strip().splitlines()[0].strip() if output.strip() else ""
    if first in LABELS:
        return first
    for lab in LABELS:
        if first.startswith(lab) and len(first) > len(lab) \
                and first[len(lab)] in " :.,;":
            return lab
    return None


def per_class_f1(confusion):
    """confusion: {(gold, pred): count}. Returns {label: (p, r, f1)}."""
    out = {}
    for lab in LABELS:
        tp = confusion.get((lab, lab), 0)
        fp = sum(c for (g, p), c in confusion.items() if p == lab and g != lab)
        fn = sum(c for (g, p), c in confusion.items() if g == lab and p != lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[lab] = {"precision": prec, "recall": rec, "f1": f1,
                    "support": sum(c for (g, p), c in confusion.items()
                                   if g == lab)}
    return out


def score_seed(gold, preds):
    """gold: {id: label}; preds: list of prediction dicts. Returns a dict."""
    n = len(gold)
    per_row = []
    latencies = []
    for p in preds:
        row_label = gold.get(p.get("id"))
        if row_label is None:
            continue
        per_row.append((row_label, parse_label(p.get("output", ""))))
        if isinstance(p.get("latency_s"), (int, float)):
            latencies.append(float(p["latency_s"]))
    counted = len(per_row)
    confusion = Counter((g, v if v is not None else "UNPARSEABLE")
                        for g, v in per_row)
    pc = per_class_f1(confusion)
    macro_f1 = sum(pc[l]["f1"] for l in LABELS) / len(LABELS)
    acc = sum(1 for g, v in per_row if g == v) / counted if counted else 0.0
    parse_fail = sum(1 for _, v in per_row if v is None)
    lat = {}
    if latencies:
        s = sorted(latencies)
        lat = {"mean": statistics.mean(s),
               "p50": s[len(s) // 2],
               "p95": s[int(len(s) * 0.95)],
               "n": len(s)}
    return {
        "n_gold": n,
        "n_scored": counted,
        "n_missing_ids": n - counted,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": pc,
        "confusion": {f"{g}||{p}": c for (g, p), c in sorted(confusion.items())},
        "parse_fail": parse_fail,
        "parse_fail_rate": parse_fail / counted if counted else 0.0,
        "latency_s": lat,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=None)
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    gold_path = Path(args.gold) if args.gold else root / "data" / "eval.jsonl"
    gold = {}
    for i, line in enumerate(open(gold_path)):
        r = json.loads(line)
        gold[f"eval-{i:03d}"] = r["label"]
    print(f"gold: {len(gold)} rows from {gold_path}")

    seeds = []
    for pred_path in args.pred:
        preds = [json.loads(l) for l in open(pred_path)]
        seed = preds[0].get("seed") if preds else None
        rep = score_seed(gold, preds)
        rep["pred_file"] = str(pred_path)
        rep["seed"] = seed
        seeds.append(rep)
        print(f"\n--- seed {seed} ({pred_path}) ---")
        print(f"  n_scored={rep['n_scored']}/{rep['n_gold']} "
              f"missing={rep['n_missing_ids']}")
        print(f"  accuracy={rep['accuracy']:.4f} "
              f"macro-F1={rep['macro_f1']:.4f} "
              f"parse-fail={rep['parse_fail']} "
              f"({rep['parse_fail_rate']:.1%})")
        for lab in LABELS:
            pc = rep["per_class"][lab]
            print(f"    {lab:22s} P={pc['precision']:.3f} "
                  f"R={pc['recall']:.3f} F1={pc['f1']:.4f} "
                  f"(support {pc['support']})")
        if rep["latency_s"]:
            l = rep["latency_s"]
            print(f"  latency mean={l['mean']:.3f}s p50={l['p50']:.3f}s "
                  f"p95={l['p95']:.3f}s (n={l['n']})")

    if len(seeds) > 1:
        mean_f1 = statistics.mean(s["macro_f1"] for s in seeds)
        mean_acc = statistics.mean(s["accuracy"] for s in seeds)
        mean_pf = statistics.mean(s["parse_fail_rate"] for s in seeds)
        print(f"\n=== MEAN over {len(seeds)} seeds ===")
        print(f"  macro-F1={mean_f1:.4f} accuracy={mean_acc:.4f} "
              f"parse-fail={mean_pf:.1%}")
        for lab in LABELS:
            mf1 = statistics.mean(s["per_class"][lab]["f1"] for s in seeds)
            print(f"    {lab:22s} mean F1={mf1:.4f}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = {"seeds": seeds}
        if len(seeds) > 1:
            report["mean"] = {
                "macro_f1": statistics.mean(s["macro_f1"] for s in seeds),
                "accuracy": statistics.mean(s["accuracy"] for s in seeds),
                "parse_fail_rate": statistics.mean(
                    s["parse_fail_rate"] for s in seeds),
                "per_class_f1": {
                    lab: statistics.mean(
                        s["per_class"][lab]["f1"] for s in seeds)
                    for lab in LABELS},
            }
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
