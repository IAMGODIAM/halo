#!/usr/bin/env python3
"""Candidate #19 — LogSqueezer: scorer.

Stdlib only. Programmatic grading, no LLM judge, no partial credit.

For each eval row (N=60) the model outputs a compressed log plus a
MANIFEST section (JSON). The scorer grades, per fixture:

  - failure-line preservation (PRIMARY): fraction of the fixture's
    planted failure_lines that appear verbatim (exact substring) in
    the COMPRESSED section. A failure line folded, truncated, or
    paraphrased away is lost — that is the failure mode Pithio's maker
    flagged ("what happens when the information being removed is the
    exact information the agent needs?").
  - token ratio (PRIMARY, paired with preservation): whitespace tokens
    in the COMPRESSED section / whitespace tokens in the raw output.
    Token rule is frozen in generate_dataset.token_count so the ratio
    is reproducible on any box with stdlib only. The manifest's own
    tokens are excluded (it is metadata, not compressed log).
  - anomaly-line preservation (secondary): same verbatim check on the
    fixture's anomaly_lines.
  - manifest accuracy (secondary): the MANIFEST JSON parses; every
    entry has kind/line/count/recovery_key; recovery keys are unique
    and match R###; every entry's count verifies against the raw log
    under its kind rule (generate_dataset.verify_manifest_entry); no
    "repeat" entry folds a failure or anomaly line. Accuracy =
    correct entries / total entries (0 if the manifest is missing or
    unparseable).
  - invalid: the prediction has no non-empty COMPRESSED section.
    Invalid counts as 0 preservation for that fixture and is reported
    separately.

The two primaries are a pair: echoing the raw log scores preservation
1.0 but ratio 1.0 (fails the compression bar); dropping the failures
scores ratio ~0 but preservation 0.0 (fails the preservation bar).
Neither alone suffices — which is the point of the entry.

Metrics reported per seed file and in the aggregate:
  preservation_rate (primary) = preserved failure lines / all failure
    lines, mean over seeds; per-kind rates reported separately.
  token_ratio_mean (primary) = mean compressed/original token ratio.
  anomaly_preservation_rate, manifest_accuracy_mean, invalid_rate,
  per-fixture full-preservation rate (fixtures with every failure line
  preserved) as a diagnostic.

Usage:
  python3 eval.py --predictions runs/base_seed617/predictions.jsonl \
      --arm base --seed 617 --out runs/base_seed617/score.json
  python3 eval.py --aggregate runs/base_seed61{7,8,9}/score.json \
      --arm base --out runs/base_aggregate.json
  python3 eval.py --selftest   # scorer discrimination check, stdlib only
"""
import argparse
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_dataset import (  # noqa: E402
    build_gold, token_count, verify_manifest_entry)

EVAL_PATH = HERE / "data" / "eval.jsonl"
SEEDS = (617, 618, 619)
KEY_RE = re.compile(r"^R\d{3}$")
MANIFEST_RE = re.compile(r"MANIFEST:\s*(\{.*\})", re.S)


def parse_prediction(text):
    """Split a prediction into (compressed_section, manifest_dict|None).

    The model continues after the prompt's trailing "COMPRESSED:", so a
    well-formed prediction starts with the compressed log and carries a
    MANIFEST: section. If no MANIFEST: marker is present the manifest
    is None (accuracy 0). If the text is empty the compressed section
    is "" (invalid).
    """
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
    # strip a leading COMPRESSED: echo, if the model re-emitted it
    compressed = re.sub(r"^\s*COMPRESSED:\s*", "", compressed, count=1)
    return compressed.strip("\n"), manifest


def validate_manifest(manifest, raw_lines, failure_lines, anomaly_lines):
    """Return (accuracy, n_entries, n_correct, problems).

    accuracy is 0.0 when the manifest is missing, unparseable, or not
    a dict with an "elided" list. Structural problems (bad key format,
    duplicate keys, a repeat entry folding a preserve line) make the
    affected entry incorrect.
    """
    problems = []
    if not isinstance(manifest, dict) or not isinstance(
            manifest.get("elided"), list):
        return 0.0, 0, 0, ["manifest missing or unparseable"]
    entries = manifest["elided"]
    if not entries:
        return 0.0, 0, 0, ["manifest has no elided entries"]
    preserve = set(failure_lines) | set(anomaly_lines)
    keys = []
    correct = 0
    for e in entries:
        ok = True
        if not isinstance(e, dict):
            problems.append("entry is not an object")
            continue
        if e.get("kind") not in ("repeat", "passed", "compiled"):
            problems.append("bad kind: %r" % (e.get("kind"),))
            ok = False
        if not isinstance(e.get("line"), str):
            problems.append("bad line field")
            ok = False
        if not isinstance(e.get("count"), int) or isinstance(
                e.get("count"), bool):
            problems.append("bad count field")
            ok = False
        key = e.get("recovery_key")
        if not isinstance(key, str) or not KEY_RE.match(key):
            problems.append("bad recovery_key: %r" % (key,))
            ok = False
        else:
            keys.append(key)
        if e.get("kind") == "repeat" and e.get("line") in preserve:
            problems.append("repeat entry folds a preserve line: %r"
                            % (e.get("line"),))
            ok = False
        if ok and not verify_manifest_entry(e, raw_lines):
            problems.append("count mismatch: %r" % (e,))
            ok = False
        correct += int(ok)
    if len(keys) != len(set(keys)):
        problems.append("duplicate recovery keys")
        correct = 0
    return correct / len(entries), len(entries), correct, problems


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
    tot_fail = tot_fail_kept = 0
    tot_anom = tot_anom_kept = 0
    ratios = []
    man_accs = []
    invalid = 0
    full = 0
    per_kind = defaultdict(lambda: {"n": 0, "fail": 0, "fail_kept": 0,
                                    "ratio_sum": 0.0})
    for row in rows:
        pred_text = preds.get(row["id"], "")
        compressed, manifest = parse_prediction(pred_text)
        raw_lines = row["raw_output"].split("\n")
        is_invalid = (compressed.strip() == "")
        if is_invalid:
            invalid += 1
        kept_fail = [fl for fl in row["failure_lines"] if fl in compressed]
        kept_anom = [al for al in row["anomaly_lines"] if al in compressed]
        n_fail = len(row["failure_lines"])
        n_anom = len(row["anomaly_lines"])
        tot_fail += n_fail
        tot_fail_kept += len(kept_fail)
        tot_anom += n_anom
        tot_anom_kept += len(kept_anom)
        ratio = (token_count(compressed) / token_count(row["raw_output"])
                 if token_count(row["raw_output"]) else 1.0)
        ratios.append(ratio)
        man_acc, n_entries, n_correct, problems = validate_manifest(
            manifest, raw_lines, row["failure_lines"], row["anomaly_lines"])
        man_accs.append(man_acc)
        if len(kept_fail) == n_fail:
            full += 1
        k = per_kind[row["kind"]]
        k["n"] += 1
        k["fail"] += n_fail
        k["fail_kept"] += len(kept_fail)
        k["ratio_sum"] += ratio
        per_item.append({
            "id": row["id"],
            "kind": row["kind"],
            "n_failure_lines": n_fail,
            "failure_lines_kept": len(kept_fail),
            "failure_lines_dropped": [fl for fl in row["failure_lines"]
                                      if fl not in compressed],
            "n_anomaly_lines": n_anom,
            "anomaly_lines_kept": len(kept_anom),
            "token_ratio": ratio,
            "manifest_accuracy": man_acc,
            "manifest_entries": n_entries,
            "manifest_correct": n_correct,
            "manifest_problems": problems,
            "invalid": is_invalid,
            "full_preservation": len(kept_fail) == n_fail,
        })
    return {
        "n": n,
        "total_failure_lines": tot_fail,
        "failure_lines_kept": tot_fail_kept,
        "preservation_rate": tot_fail_kept / tot_fail,
        "total_anomaly_lines": tot_anom,
        "anomaly_lines_kept": tot_anom_kept,
        "anomaly_preservation_rate": tot_anom_kept / tot_anom,
        "token_ratio_mean": sum(ratios) / len(ratios),
        "token_ratio_per_kind": {
            k: v["ratio_sum"] / v["n"] for k, v in sorted(per_kind.items())
        },
        "preservation_rate_per_kind": {
            k: v["fail_kept"] / v["fail"]
            for k, v in sorted(per_kind.items())
        },
        "manifest_accuracy_mean": sum(man_accs) / len(man_accs),
        "invalid": invalid,
        "invalid_rate": invalid / n,
        "full_preservation_fixtures": full,
        "full_preservation_rate": full / n,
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
    per_kind_pres = {}
    per_kind_ratio = {}
    for k in scores[0]["preservation_rate_per_kind"]:
        per_kind_pres[k] = sum(
            s["preservation_rate_per_kind"][k] for s in scores) / 3
        per_kind_ratio[k] = sum(
            s["token_ratio_per_kind"][k] for s in scores) / 3
    return {
        "arm": arm,
        "n_per_seed": 60,
        "seeds": seeds,
        "total_failure_lines_per_seed":
            scores[0]["total_failure_lines"],
        "preservation_rate_mean": mean("preservation_rate"),
        "preservation_rate_per_seed": [s["preservation_rate"]
                                       for s in scores],
        "preservation_rate_per_kind_mean": per_kind_pres,
        "token_ratio_mean": mean("token_ratio_mean"),
        "token_ratio_per_seed": [s["token_ratio_mean"] for s in scores],
        "token_ratio_per_kind_mean": per_kind_ratio,
        "anomaly_preservation_rate_mean": mean(
            "anomaly_preservation_rate"),
        "manifest_accuracy_mean": mean("manifest_accuracy_mean"),
        "invalid_rate_mean": mean("invalid_rate"),
        "full_preservation_rate_mean": mean("full_preservation_rate"),
    }


def selftest():
    """Scorer discrimination check (stdlib only, no model).

    Builds five synthetic prediction sets over the sealed eval rows and
    scores each. Expected (asserted):
      gold      — preservation 1.0, mean ratio <= 0.50, manifest 1.0
      identity  — preservation 1.0, ratio 1.0, manifest 0.0 (no manifest)
      truncated — preservation 0.0 (all preserve lines removed)
      garbage   — preservation 0.0 (prose, no log lines kept; not
                  "invalid" — invalid means an empty COMPRESSED section)
      empty     — invalid 60/60, preservation 0.0
      drop-one  — preservation (F-1)/F per fixture, manifest 1.0
      bad-count — preservation 1.0, manifest accuracy 0.0
    """
    from generate_dataset import BUILDERS
    rows = [json.loads(line) for line in open(EVAL_PATH)]
    assert len(rows) == 60
    total_fail = sum(len(r["failure_lines"]) for r in rows)

    def write_preds(path, fn):
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"],
                                    "prediction": fn(r)}) + "\n")

    def gold_pred(r):
        return ("COMPRESSED:\n" + r["gold_compressed"] + "\nMANIFEST:\n"
                + json.dumps(r["gold_manifest"]))

    def identity_pred(r):
        return "COMPRESSED:\n" + r["raw_output"]

    def truncated_pred(r):
        keep = [l for l in r["raw_output"].split("\n")
                if l not in set(r["failure_lines"])
                and l not in set(r["anomaly_lines"])]
        return "COMPRESSED:\n" + "\n".join(keep)

    def garbage_pred(r):
        return "I cannot compress this."

    def empty_pred(r):
        return ""

    def drop_one_pred(r):
        lines = r["gold_compressed"].split("\n")
        drop = r["failure_lines"][0]
        lines = [l for l in lines if l != drop]
        return ("COMPRESSED:\n" + "\n".join(lines) + "\nMANIFEST:\n"
                + json.dumps(r["gold_manifest"]))

    def bad_count_pred(r):
        man = json.loads(json.dumps(r["gold_manifest"]))
        for e in man["elided"]:
            e["count"] += 1
        return ("COMPRESSED:\n" + r["gold_compressed"] + "\nMANIFEST:\n"
                + json.dumps(man))

    cases = {
        "gold": (gold_pred, {"pres": 1.0, "man": 1.0, "ratio_max": 0.50}),
        "identity": (identity_pred, {"pres": 1.0, "man": 0.0,
                                     "ratio": 1.0}),
        "truncated": (truncated_pred, {"pres": 0.0}),
        "garbage": (garbage_pred, {"pres": 0.0, "invalid": 0}),
        "empty": (empty_pred, {"pres": 0.0, "invalid": 60}),
        "drop-one": (drop_one_pred, {
            "pres": (total_fail - 60) / total_fail, "man": 1.0}),
        "bad-count": (bad_count_pred, {"pres": 1.0, "man": 0.0}),
    }
    with tempfile.TemporaryDirectory() as td:
        for name, (fn, exp) in cases.items():
            p = str(Path(td) / (name + ".jsonl"))
            write_preds(p, fn)
            s = score(p)
            print(f"{name:10s} preservation {s['preservation_rate']:.4f} "
                  f"({s['failure_lines_kept']}/{s['total_failure_lines']}) "
                  f"ratio {s['token_ratio_mean']:.4f} "
                  f"anomaly {s['anomaly_preservation_rate']:.4f} "
                  f"manifest {s['manifest_accuracy_mean']:.4f} "
                  f"invalid {s['invalid']}")
            if "pres" in exp:
                assert abs(s["preservation_rate"] - exp["pres"]) < 1e-9, \
                    (name, s["preservation_rate"], exp["pres"])
            if "man" in exp:
                assert abs(s["manifest_accuracy_mean"]
                           - exp["man"]) < 1e-9, (name, exp["man"])
            if "ratio" in exp:
                assert abs(s["token_ratio_mean"] - exp["ratio"]) < 1e-9
            if "ratio_max" in exp:
                assert s["token_ratio_mean"] <= exp["ratio_max"]
            if "invalid" in exp:
                assert s["invalid"] == exp["invalid"]
    print("selftest: all scorer checks PASS "
          "(gold/truncated/garbage/drop-one/bad-count discriminate)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions")
    ap.add_argument("--arm", choices=["base", "tuned"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--aggregate", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.aggregate:
        assert args.out, "--out is required"
        result = aggregate(args.aggregate, args.arm)
    else:
        assert args.predictions and args.seed in SEEDS and args.out, (
            "score mode needs --predictions, --seed in {617, 618, 619} "
            "and --out")
        result = score(args.predictions)
        result["arm"] = args.arm
        result["seed"] = args.seed
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    if args.aggregate:
        print(f"{args.arm}: preservation "
              f"{result['preservation_rate_mean']:.4f} "
              f"ratio {result['token_ratio_mean']:.4f} "
              f"(mean over seeds {SEEDS}, N=60 per seed, "
              f"{result['total_failure_lines_per_seed']} failure lines)")
    else:
        print(f"{args.arm} seed {args.seed}: preservation "
              f"{result['preservation_rate']:.4f} "
              f"({result['failure_lines_kept']}/"
              f"{result['total_failure_lines']})  ratio "
              f"{result['token_ratio_mean']:.4f}  anomaly "
              f"{result['anomaly_preservation_rate']:.4f}  manifest "
              f"{result['manifest_accuracy_mean']:.4f}  invalid "
              f"{result['invalid']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
