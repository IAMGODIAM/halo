#!/usr/bin/env python3
"""Chancellor recount for #19 LogSqueezer (retrain, 2026-12-09).

A FRESH, INDEPENDENT re-measurement from the raw prediction files — it does
NOT import eval.py and does NOT read eval.py's score JSONs for its own
numbers. It implements the frozen scoring rules directly (same rules as the
frozen manifest + generate_dataset, re-derived here):
  - failure/anomaly-line preservation: exact-substring check of each planted
    line in the COMPRESSED section.
  - token ratio: whitespace tokens (len(text.split())) in COMPRESSED /
    whitespace tokens in raw; manifest tokens excluded.
  - manifest accuracy: MANIFEST JSON parses; every entry has kind in
    (repeat, passed, compiled), a str line, an int count, a recovery key
    matching ^R\\d{3}$; no "repeat" entry folds a preserve line; the count
    verifies against the raw log under its kind rule (repeat = exact
    occurrences of the line; passed = raw lines containing " PASSED [";
    compiled = raw lines containing "Building CXX object"); duplicate
    recovery keys zero the whole manifest.
  - invalid: no non-empty COMPRESSED section.
It then COMPARES its numbers against eval.py's per-seed score JSONs and
aggregates (to 4 decimals) and declares the Chancellor verdict from the
RECOUNT numbers, not from eval.py's aggregates.

Usage (CPU, stdlib only, on the operator machine against the mirrored files):
  python3 chancellor_recount.py --eval <path to data/eval.jsonl> \\
      --runs <mirror dir holding base_seed617/predictions.jsonl etc> \\
      --scores <mirror dir holding base_seed617/score.json etc> \\
      --out chancellor-recount.json
Exit 0 only if the recount reproduces eval.py's numbers AND the frozen bar
holds on the recount numbers.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

SEEDS = (617, 618, 619)
MANIFEST_RE = re.compile(r"MANIFEST:\s*(\{.*\})", re.S)
KEY_RE = re.compile(r"^R\d{3}$")


def token_count(text):
    return len(text.split())


def parse_prediction(text):
    if not text:
        return "", None
    m = MANIFEST_RE.search(text)
    if m:
        compressed = text[:m.start()]
        try:
            manifest = json.loads(m.group(1))
        except json.JSONDecodeError:
            manifest = None
    else:
        compressed = text
        manifest = None
    compressed = re.sub(r"^\s*COMPRESSED:\s*", "", compressed, count=1)
    return compressed.strip("\n"), manifest


def count_ok(entry, raw_lines):
    kind, line, count = entry.get("kind"), entry.get("line"), entry.get("count")
    if kind == "repeat":
        return count == sum(1 for l in raw_lines if l == line)
    if kind == "passed":
        return count == sum(1 for l in raw_lines if " PASSED [" in l)
    if kind == "compiled":
        return count == sum(1 for l in raw_lines if "Building CXX object" in l)
    return False


def validate_manifest(manifest, raw_lines, failure_lines, anomaly_lines):
    if not isinstance(manifest, dict) or not isinstance(manifest.get("elided"), list):
        return 0.0, 0, 0
    entries = manifest["elided"]
    if not entries:
        return 0.0, 0, 0
    preserve = set(failure_lines) | set(anomaly_lines)
    keys, correct = [], 0
    for e in entries:
        if not isinstance(e, dict):
            continue
        ok = True
        if e.get("kind") not in ("repeat", "passed", "compiled"):
            ok = False
        if not isinstance(e.get("line"), str):
            ok = False
        if not isinstance(e.get("count"), int) or isinstance(e.get("count"), bool):
            ok = False
        key = e.get("recovery_key")
        if not isinstance(key, str) or not KEY_RE.match(key):
            ok = False
        else:
            keys.append(key)
        if e.get("kind") == "repeat" and e.get("line") in preserve:
            ok = False
        if ok and not count_ok(e, raw_lines):
            ok = False
        correct += int(ok)
    if len(keys) != len(set(keys)):
        correct = 0
    return correct / len(entries), len(entries), correct


def score_arm(eval_rows, pred_path):
    preds = {}
    for line in open(pred_path):
        p = json.loads(line)
        preds[p["id"]] = p.get("prediction", "")
    assert len(preds) == len(eval_rows), (
        f"{pred_path}: {len(preds)} preds, eval has {len(eval_rows)}")
    tot_fail = tot_kept = tot_anom = tot_anom_kept = 0
    ratios, man_accs, invalid, full = [], [], 0, 0
    per_kind = defaultdict(lambda: {"n": 0, "fail": 0, "kept": 0, "ratio": 0.0})
    for row in eval_rows:
        compressed, manifest = parse_prediction(preds.get(row["id"], ""))
        raw_lines = row["raw_output"].split("\n")
        if compressed.strip() == "":
            invalid += 1
        kept = [fl for fl in row["failure_lines"] if fl in compressed]
        kept_a = [al for al in row["anomaly_lines"] if al in compressed]
        tot_fail += len(row["failure_lines"])
        tot_kept += len(kept)
        tot_anom += len(row["anomaly_lines"])
        tot_anom_kept += len(kept_a)
        ratio = (token_count(compressed) / token_count(row["raw_output"])
                 if token_count(row["raw_output"]) else 1.0)
        ratios.append(ratio)
        acc, _, _ = validate_manifest(manifest, raw_lines,
                                      row["failure_lines"], row["anomaly_lines"])
        man_accs.append(acc)
        if len(kept) == len(row["failure_lines"]):
            full += 1
        k = per_kind[row["kind"]]
        k["n"] += 1
        k["fail"] += len(row["failure_lines"])
        k["kept"] += len(kept)
        k["ratio"] += ratio
    return {
        "n": len(eval_rows),
        "total_failure_lines": tot_fail,
        "failure_lines_kept": tot_kept,
        "preservation_rate": tot_kept / tot_fail,
        "anomaly_preservation_rate": tot_anom_kept / tot_anom,
        "token_ratio_mean": sum(ratios) / len(ratios),
        "manifest_accuracy_mean": sum(man_accs) / len(man_accs),
        "invalid": invalid,
        "invalid_rate": invalid / len(eval_rows),
        "full_preservation_fixtures": full,
        "full_preservation_rate": full / len(eval_rows),
        "preservation_rate_per_kind": {k: v["kept"] / v["fail"] for k, v in sorted(per_kind.items())},
        "token_ratio_per_kind": {k: v["ratio"] / v["n"] for k, v in sorted(per_kind.items())},
    }


def close(a, b, tol=1e-4):
    return abs(a - b) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eval_rows = [json.loads(l) for l in open(a.eval)]
    assert len(eval_rows) == 60, f"eval rows {len(eval_rows)}, expected 60"
    runs, scores = Path(a.runs), Path(a.scores)
    report = {"arms": {}, "comparison": {}, "frozen_bar": {}, "verdict": None}
    ok = True
    for arm in ("base", "tuned"):
        per_seed = []
        for seed in SEEDS:
            pred = runs / f"{arm}_seed{seed}" / "predictions.jsonl"
            rec = score_arm(eval_rows, pred)
            rec["seed"] = seed
            per_seed.append(rec)
            sj = json.loads((scores / f"{arm}_seed{seed}" / "score.json").read_text())
            diffs = {}
            for key in ("preservation_rate", "token_ratio_mean",
                        "anomaly_preservation_rate", "manifest_accuracy_mean",
                        "invalid_rate", "full_preservation_rate"):
                d = abs(rec[key] - sj[key])
                diffs[key] = round(d, 6)
                if not close(rec[key], sj[key]):
                    ok = False
            for k in rec["preservation_rate_per_kind"]:
                if not close(rec["preservation_rate_per_kind"][k],
                             sj["preservation_rate_per_kind"][k]):
                    ok = False
                    diffs[f"pres_per_kind[{k}]"] = abs(
                        rec["preservation_rate_per_kind"][k]
                        - sj["preservation_rate_per_kind"][k])
                if not close(rec["token_ratio_per_kind"][k],
                             sj["token_ratio_per_kind"][k]):
                    ok = False
                    diffs[f"ratio_per_kind[{k}]"] = abs(
                        rec["token_ratio_per_kind"][k]
                        - sj["token_ratio_per_kind"][k])
            report["comparison"][f"{arm}_seed{seed}"] = {
                "max_abs_diff": max(diffs.values()) if diffs else 0.0,
                "diffs": diffs,
                "match_4dp": all(close(rec[k], sj[k]) for k in
                                 ("preservation_rate", "token_ratio_mean",
                                  "anomaly_preservation_rate", "manifest_accuracy_mean",
                                  "invalid_rate", "full_preservation_rate")),
            }
        agg = json.loads((scores / f"{arm}_aggregate.json").read_text())
        rec_mean_pres = sum(s["preservation_rate"] for s in per_seed) / 3
        rec_mean_ratio = sum(s["token_ratio_mean"] for s in per_seed) / 3
        agg_match = (close(rec_mean_pres, agg["preservation_rate_mean"])
                     and close(rec_mean_ratio, agg["token_ratio_mean"]))
        if not agg_match:
            ok = False
        report["arms"][arm] = {
            "preservation_per_seed": [round(s["preservation_rate"], 4) for s in per_seed],
            "preservation_mean_recount": round(rec_mean_pres, 4),
            "preservation_mean_evalpy": round(agg["preservation_rate_mean"], 4),
            "ratio_per_seed": [round(s["token_ratio_mean"], 4) for s in per_seed],
            "ratio_mean_recount": round(rec_mean_ratio, 4),
            "ratio_mean_evalpy": round(agg["token_ratio_mean"], 4),
            "anomaly_mean_recount": round(sum(s["anomaly_preservation_rate"] for s in per_seed) / 3, 4),
            "manifest_mean_recount": round(sum(s["manifest_accuracy_mean"] for s in per_seed) / 3, 4),
            "aggregate_match_4dp": agg_match,
        }
    tuned = report["arms"]["tuned"]
    bar_pass = (tuned["preservation_mean_recount"] >= 0.98
                and tuned["ratio_mean_recount"] <= 0.50)
    report["frozen_bar"] = {
        "preservation_gte_0.98": tuned["preservation_mean_recount"] >= 0.98,
        "ratio_lte_0.50": tuned["ratio_mean_recount"] <= 0.50,
        "pass_on_recount_numbers": bar_pass,
    }
    report["verdict"] = "CHANCELLOR PASS" if (ok and bar_pass) else "CHANCELLOR FAIL"
    report["recount_reproduces_evalpy_4dp"] = ok
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if (ok and bar_pass) else 1


if __name__ == "__main__":
    sys.exit(main())
