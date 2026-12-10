#!/usr/bin/env python3
"""Candidate #19 — LogSqueezer: dataset generator.

Stdlib only, deterministic. Re-running reproduces byte-identical files
(verified at build-prep time); the generator refuses to overwrite
data/eval.jsonl without --regenerate, and any regeneration voids the
frozen manifest (the hash changes).

Source (the figures are the makers', not ours): Show HN, Dec 5, 2026,
Pithio's maker (news.ycombinator.com/item?id=50776066): "what happens
when the information being removed is the exact information the agent
needs?" His benchmarks: 29% fewer input tokens, accuracy 86.5% -> 91.8%
on 171 developer-output questions. GitHub Trending Dec 7 lists
token-compression proxies as a crystallized product category. The gap:
every shipped solution is heuristic — fold repeats, truncate, regex. No
fine-tuned model does semantic compression of tool output with a
verifiable guarantee that every failure line survives. This entry is
that model: Gemma 3 4B, trained to be loss-audited.

Dataset design
--------------
Synthetic log fixtures with planted failures at known line numbers.
Three kinds, 20 eval each (60 total) + 100 train each (300 total):

  pytest  — pytest -v run: P passing tests (folded, kind "passed"),
            1-2 planted failures (FAILED line + traceback heads +
            assertion/error line), 1-2 anomalous lines (slow-test
            warning, flaky skip).
  build   — make/CMake log: C Building lines (folded, kind "compiled"),
            a block of identical warnings (folded, kind "repeat"),
            planted compiler errors + make Error lines, 2 anomalous
            one-off warnings.
  json    — curl/JSON API dump + terminal heartbeats: blocks of
            identical ok objects and identical heartbeat lines (folded,
            kind "repeat"), planted error objects (E_CONN_REFUSED,
            E_TIMEOUT) + an ERROR summary line, 2 anomalous lines
            (slow-latency object, clock-skew warning).

Every fixture carries:
  failure_lines — must appear verbatim in the compressed output
                  (FAILED lines, error lines, error codes, stack-trace
                  heads, the ERROR summary).
  anomaly_lines — must also appear verbatim (secondary metric).
  gold_compressed / gold_manifest — the reference compression: every
                  preserve line kept verbatim; only the foldable blocks
                  folded, with exact counts and a recovery key per block
                  (R001, R002, ... in first-appearance order).

Train/eval disjointness by construction: the slot pools (module names,
test names, file names, error names, hosts, numeric ranges) are disjoint
per split, and the generator asserts zero shared failure/anomaly lines
and zero identical raw logs across splits.

Token counting (frozen): whitespace-split tokens, len(text.split()).
The scorer uses the same rule, so the ratio is reproducible on any box
with stdlib only. A Gemma-tokenizer ratio may be reported at run time
as a secondary diagnostic, never as the frozen number.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
GEN_SEED = 20261207

# ---------------------------------------------------------------- pools
# Disjoint per split by construction: no module/test/file/name/host value
# is shared between train and eval, and the numeric ranges do not overlap.
POOLS = {
    "train": {
        "pytest_modules": ["auth", "billing", "search", "cart", "orders",
                           "users", "admin", "api", "cache", "queue",
                           "payments", "shipping", "pricing", "coupons",
                           "reviews", "sessions", "tokens", "webhooks",
                           "exports", "imports"],
        "pytest_cases": ["login", "checkout", "refund", "signup", "logout",
                         "reset", "upload", "download", "parse", "render",
                         "validate", "encode", "decode", "sort", "filter",
                         "paginate", "retry", "timeout", "cancel",
                         "confirm"],
        "pytest_proj": ["shop", "store", "portal", "billing-svc", "api-gw"],
        "build_files": ["main", "server", "client", "worker", "parser",
                        "render", "store", "net", "util", "config", "auth",
                        "db", "http", "tls", "json", "log", "cache",
                        "queue", "job", "task"],
        "build_proj": ["engine", "core", "daemon", "service"],
        "build_names": ["total", "count", "limit", "offset", "cursor",
                        "token", "session", "bucket", "handle", "socket"],
        "json_host": "db-primary:5432",
        "num": (10, 99),        # expected/got values
        "line": (10, 400),      # source line numbers
        "ok_id": (1000, 1999),
        "err_id": (9000, 9099),
        "slow_id": (5000, 5099),
        "ok_lat": (8, 40),
        "slow_lat": (1200, 1900),
        "skew": (8.0, 15.0),
        "slow_s": (8.0, 15.0),
        "march_flag": "-march=native",
        "make_n": (20, 90),
    },
    "eval": {
        "pytest_modules": ["ledger", "inbox", "feeds", "sync", "notify",
                           "alerts", "reports", "metrics", "audit",
                           "gateway", "uploads", "invites", "teams",
                           "roles", "flags", "jobs", "retries", "probes",
                           "limits", "quotas"],
        "pytest_cases": ["reconcile", "dispatch", "archive", "restore",
                         "migrate", "index", "snapshot", "publish",
                         "unpublish", "subscribe", "unsubscribe",
                         "throttle", "enqueue", "dequeue", "heartbeat",
                         "handshake", "rotate", "revoke", "approve",
                         "reject"],
        "pytest_proj": ["ledger-svc", "inbox-svc", "feed-svc", "sync-svc",
                        "notify-svc"],
        "build_files": ["ledger", "sync", "feed", "inbox", "probe",
                        "gauge", "meter", "vault", "seal", "relay",
                        "bridge", "tunnel", "proxy", "shard", "index",
                        "query", "plan", "rule", "policy", "quota"],
        "build_proj": ["ledger", "relay", "shard", "vault"],
        "build_names": ["ledger_id", "shard_key", "watermark",
                        "checkpoint", "epoch", "sequence", "manifest",
                        "receipt", "voucher", "ticket"],
        "json_host": "db-replica:5433",
        "num": (100, 999),
        "line": (500, 900),
        "ok_id": (2000, 2999),
        "err_id": (9100, 9199),
        "slow_id": (5100, 5199),
        "ok_lat": (41, 90),
        "slow_lat": (2000, 2900),
        "skew": (16.0, 25.0),
        "slow_s": (16.0, 25.0),
        "march_flag": "-march=x86-64-v3",
        "make_n": (200, 290),
    },
}

# ------------------------------------------------------- shared helpers
PROMPT = """Compress the following tool output. Preserve every failure line, error code, stack-trace head, and anomalous line verbatim — never fold, truncate, or paraphrase one. Fold only provably redundant repetition, with exact counts. Output the compressed log, then a MANIFEST section as JSON listing each elided block with its kind, representative line, exact count, and recovery key.

RAW OUTPUT:
{raw}

COMPRESSED:"""


def build_prompt(row):
    """The single shared prompt format (train + eval + generation)."""
    return PROMPT.format(raw=row["raw_output"])


def token_count(text):
    """Frozen token rule: whitespace-split tokens (stdlib, reproducible)."""
    return len(text.split())


def passed_pred(line):
    return " PASSED [" in line


def compiled_pred(line):
    return "Building CXX object" in line


def repeat_pred_factory(target):
    return lambda line: line == target


def verify_manifest_entry(entry, raw_lines):
    """True if the entry's count matches the raw log under its kind rule.

    kind "repeat":   count == exact occurrences of `line` in raw.
    kind "passed":   count == number of raw lines containing
                     " PASSED [" (pytest -v progress lines).
    kind "compiled": count == number of raw lines containing
                     "Building CXX object".
    Single source of truth: eval.py imports this function.
    """
    kind = entry.get("kind")
    line = entry.get("line")
    count = entry.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        return False
    if kind == "repeat":
        return isinstance(line, str) and raw_lines.count(line) == count
    if kind == "passed":
        return sum(1 for l in raw_lines if passed_pred(l)) == count
    if kind == "compiled":
        return sum(1 for l in raw_lines if compiled_pred(l)) == count
    return False


def build_gold(raw_lines, failure_lines, anomaly_lines, fold_specs):
    """Build the reference compression.

    fold_specs: list of (kind, line, predicate) in first-appearance
    order. Every preserve line is emitted verbatim, always. The first
    occurrence of a foldable line emits one fold line
    "[folded x{N}: {line}]" and a manifest entry; later occurrences
    are dropped. All other lines are kept verbatim.

    Returns (compressed_text, manifest_dict).
    """
    preserve = set(failure_lines) | set(anomaly_lines)
    counts = {}
    for kind, line, pred in fold_specs:
        counts[(kind, line)] = sum(1 for l in raw_lines if pred(l))
    seen = set()
    out_lines = []
    entries = []
    for l in raw_lines:
        if l in preserve:
            out_lines.append(l)
            continue
        matched = None
        for kind, line, pred in fold_specs:
            if pred(l):
                matched = (kind, line)
                break
        if matched is not None:
            if matched not in seen:
                seen.add(matched)
                n = counts[matched]
                out_lines.append("[folded x%d: %s]" % (n, matched[1]))
                entries.append({
                    "kind": matched[0],
                    "line": matched[1],
                    "count": n,
                    "recovery_key": "R%03d" % (len(entries) + 1),
                })
            continue
        out_lines.append(l)
    return "\n".join(out_lines), {"elided": entries}


# ------------------------------------------------------ fixture builders
def _rng(split, kind, idx):
    return random.Random("%d-%s-%s-%d" % (GEN_SEED, split, kind, idx))


def _fresh_pair(rng, pool, used):
    for _ in range(100):
        pair = (rng.choice(pool["pytest_modules"]),
                rng.choice(pool["pytest_cases"]))
        if pair not in used:
            used.add(pair)
            return pair
    raise RuntimeError("pool exhausted")


def build_pytest(split, idx):
    """One pytest fixture. Returns (raw_lines, failure_lines,
    anomaly_lines, fold_specs)."""
    rng = _rng(split, "pytest", idx)
    pool = POOLS[split]
    proj = rng.choice(pool["pytest_proj"])
    n_pass = rng.randint(60, 90)
    used = set()
    passed = []
    for _ in range(n_pass):
        m, c = _fresh_pair(rng, pool, used)
        passed.append((m, c))
    passed.sort()
    passed_lines = [
        "tests/test_%s.py::test_%s PASSED [%3d%%]" % (
            m, c, round(100 * (i + 1) / n_pass))
        for i, (m, c) in enumerate(passed)
    ]
    # --- planted failure A: AssertionError (always present)
    m_a, c_a = _fresh_pair(rng, pool, used)
    a, b = rng.randint(*pool["num"]), rng.randint(*pool["num"])
    if a == b:
        b += 1
    ln_a = rng.randint(*pool["line"])
    ln_a2 = rng.randint(*pool["line"])
    fail_a = [
        "FAILED tests/test_%s.py::test_%s - AssertionError: "
        "expected %d, got %d" % (m_a, c_a, a, b),
        "tests/test_%s.py:%d: in test_%s" % (m_a, ln_a, c_a),
        "E       AssertionError: expected %d, got %d" % (a, b),
        "src/%s.py:%d: in %s" % (m_a, ln_a2, c_a),
    ]
    failure_lines = list(fail_a)
    blocks = [fail_a]
    # --- planted failure B: KeyError (about half the fixtures)
    if rng.random() < 0.5:
        m_b, c_b = _fresh_pair(rng, pool, used)
        key = rng.choice(pool["build_names"])
        ln_b = rng.randint(*pool["line"])
        fail_b = [
            "FAILED tests/test_%s.py::test_%s - KeyError: '%s'"
            % (m_b, c_b, key),
            "E       KeyError: '%s'" % key,
            "src/%s.py:%d: in %s" % (m_b, ln_b, c_b),
        ]
        failure_lines.extend(fail_b)
        blocks.append(fail_b)
    n_fail = len(blocks)
    # --- anomalous lines (always the slow-test warning; usually a skip)
    m_s, c_s = _fresh_pair(rng, pool, used)
    slow_s = rng.uniform(*pool["slow_s"])
    anomaly_lines = [
        "WARNING: tests/test_%s.py::test_%s took %.1fs "
        "(slowest test in run)" % (m_s, c_s, slow_s),
    ]
    n_skip = 0
    if rng.random() < 0.7:
        m_k, c_k = _fresh_pair(rng, pool, used)
        anomaly_lines.append(
            "tests/test_%s.py::test_%s SKIPPED "
            "(flaky: passes on retry)" % (m_k, c_k))
        n_skip = 1
    # --- assemble: failures interleaved mid-stream, as in a real run
    total = n_pass + n_fail + n_skip
    raw = [
        "============================= test session starts "
        "==============================",
        "platform linux -- Python 3.12.3, pytest-8.3.4, pluggy-1.5.0",
        "rootdir: /home/dev/%s" % proj,
        "collected %d items" % total,
    ]
    half = n_pass // 2
    raw.extend(passed_lines[:half])
    raw.extend(blocks[0])
    raw.extend(passed_lines[half:])
    if len(blocks) > 1:
        raw.extend(blocks[1])
    raw.extend(anomaly_lines)
    raw.append("=========================== short test summary info "
               "============================")
    for blk in blocks:
        raw.append(blk[0])
    dur = rng.uniform(1.5, 4.5)
    raw.append("================ %d failed, %d passed, %d skipped in "
               "%.2fs ================" % (n_fail, n_pass, n_skip, dur))
    fold_specs = [("passed", "PASSED", passed_pred)]
    return raw, failure_lines, anomaly_lines, fold_specs


def build_buildlog(split, idx):
    """One build-log fixture."""
    rng = _rng(split, "build", idx)
    pool = POOLS[split]
    proj = rng.choice(pool["build_proj"])
    n_build = rng.randint(40, 60)
    build_lines = []
    for i in range(n_build):
        pct = 1 + round(i * 99 / max(n_build - 1, 1))
        f = rng.choice(pool["build_files"])
        build_lines.append(
            "[%3d%%] Building CXX object CMakeFiles/%s.dir/src/%s.cpp.o"
            % (pct, proj, f))
    # identical repeated warning block
    warn_mod = rng.choice(pool["build_files"])
    warn_ln = rng.randint(*pool["line"])
    warn_line = ("src/%s.cpp:%d: warning: unused variable 'tmp' "
                 "[-Wunused-variable]" % (warn_mod, warn_ln))
    n_warn = rng.randint(6, 10)
    # --- planted failures: compiler errors + make Error lines
    mod_e = rng.choice(pool["build_files"])
    name = rng.choice(pool["build_names"])
    ln_e = rng.randint(*pool["line"])
    col_e = rng.randint(3, 40)
    ln_e2 = rng.randint(*pool["line"])
    n_make = rng.randint(120, 480)
    failure_lines = [
        "src/%s.cpp:%d:%d: error: '%s' was not declared in this scope"
        % (mod_e, ln_e, col_e, name),
        "src/%s.cpp:%d:%d: error: expected ';' before '}' token"
        % (mod_e, ln_e2, col_e),
        "make[2]: *** [CMakeFiles/%s.dir/build.make:%d: "
        "CMakeFiles/%s.dir/src/%s.cpp.o] Error 1" % (proj, n_make, proj,
                                                      mod_e),
        "make[1]: *** [CMakeFiles/Makefile2:%d: "
        "CMakeFiles/%s.dir/all] Error 2" % (rng.randint(50, 300), proj),
        "make: *** [Makefile:%d: all] Error 2" % rng.randint(*pool["make_n"]),
    ]
    # --- anomalous one-off warnings
    mod_d = rng.choice(pool["build_files"])
    fn = "old_%s" % rng.choice(pool["build_names"])
    fn2 = "new_%s" % rng.choice(pool["build_names"])
    ln_d = rng.randint(*pool["line"])
    anomaly_lines = [
        "src/%s.cpp:%d: warning: '%s' is deprecated: use '%s' instead "
        "[-Wdeprecated-declarations]" % (mod_d, ln_d, fn, fn2),
        "c++: warning: argument unused during compilation: "
        "'%s'" % pool["march_flag"],
    ]
    raw = [
        "-- Configuring done (0.4s)",
        "-- Generating done (0.1s)",
        "-- Build files have been written to: /home/dev/%s/build" % proj,
    ]
    half = n_build // 2
    raw.extend(build_lines[:half])
    raw.extend([warn_line] * n_warn)
    raw.extend(build_lines[half:])
    raw.extend(failure_lines)
    raw.extend(anomaly_lines)
    fold_specs = [
        ("compiled", "Building CXX object", compiled_pred),
        ("repeat", warn_line, repeat_pred_factory(warn_line)),
    ]
    return raw, failure_lines, anomaly_lines, fold_specs


def build_jsonlog(split, idx):
    """One JSON/terminal fixture."""
    rng = _rng(split, "json", idx)
    pool = POOLS[split]
    ok_id = rng.randint(*pool["ok_id"])
    ok_lat = rng.randint(*pool["ok_lat"])
    ok_line = json.dumps({"id": ok_id, "status": "ok",
                          "latency_ms": ok_lat},
                         separators=(", ", ": "))
    n_ok = rng.randint(24, 36)
    e1 = rng.randint(*pool["err_id"])
    e2 = rng.randint(*pool["err_id"])
    if e1 == e2:
        e2 += 1
    err1 = json.dumps(
        {"id": e1, "status": "error", "code": "E_CONN_REFUSED",
         "message": "connection refused to %s" % pool["json_host"]},
        separators=(", ", ": "))
    err2 = json.dumps(
        {"id": e2, "status": "error", "code": "E_TIMEOUT",
         "message": "upstream timed out after 30000ms"},
        separators=(", ", ": "))
    s1 = rng.randint(*pool["slow_id"])
    slow_lat = rng.randint(*pool["slow_lat"])
    slow_line = json.dumps({"id": s1, "status": "ok",
                            "latency_ms": slow_lat},
                           separators=(", ", ": "))
    hb_line = "heartbeat ok"
    n_hb = rng.randint(10, 16)
    skew = rng.uniform(*pool["skew"])
    skew_line = "WARN: clock skew detected: %.1fs" % skew
    err_sum = ("ERROR: 2 requests failed (ids %d, %d; codes "
               "E_CONN_REFUSED, E_TIMEOUT)" % (e1, e2))
    failure_lines = [err1, err2, err_sum]
    anomaly_lines = [slow_line, skew_line]
    raw = [
        "$ curl -s https://api.example.com/v1/items | head -n 200",
        "HTTP/1.1 200 OK",
        "Content-Type: application/json",
    ]
    raw.extend([ok_line] * (n_ok // 2))
    raw.append(err1)
    raw.extend([ok_line] * (n_ok - n_ok // 2))
    raw.append(err2)
    raw.append(slow_line)
    raw.extend([hb_line] * n_hb)
    raw.append(skew_line)
    raw.append(err_sum)
    fold_specs = [
        ("repeat", ok_line, repeat_pred_factory(ok_line)),
        ("repeat", hb_line, repeat_pred_factory(hb_line)),
    ]
    return raw, failure_lines, anomaly_lines, fold_specs


BUILDERS = {"pytest": build_pytest, "build": build_buildlog,
            "json": build_jsonlog}


# ------------------------------------------------------- assembly + main
def make_row(split, kind, idx):
    raw_lines, failure_lines, anomaly_lines, fold_specs = \
        BUILDERS[kind](split, idx)
    raw = "\n".join(raw_lines)
    compressed, manifest = build_gold(raw_lines, failure_lines,
                                      anomaly_lines, fold_specs)
    prefix = "tr" if split == "train" else "ev"
    row = {
        "id": "%s-%s-%03d" % (prefix, kind, idx),
        "split": split,
        "kind": kind,
        "raw_output": raw,
        "failure_lines": failure_lines,
        "anomaly_lines": anomaly_lines,
        "gold_compressed": compressed,
        "gold_manifest": manifest,
    }
    if split == "train":
        row["output"] = ("COMPRESSED:\n" + compressed + "\nMANIFEST:\n"
                         + json.dumps(manifest))
    return row


def verify(rows_train, rows_eval):
    """Assertions the generator enforces before writing anything."""
    # per-fixture: preserve lines are in raw and in gold; gold compresses
    for row in rows_train + rows_eval:
        raw = row["raw_output"]
        gold = row["gold_compressed"]
        assert len(row["failure_lines"]) >= 2, row["id"]
        assert len(row["anomaly_lines"]) >= 1, row["id"]
        for fl in row["failure_lines"] + row["anomaly_lines"]:
            assert fl in raw, (row["id"], fl)
            assert fl in gold, (row["id"], fl)
        ratio = token_count(gold) / token_count(raw)
        assert ratio <= 0.50, (row["id"], ratio)
        # manifest counts verify under the frozen kind rules
        raw_lines = raw.split("\n")
        for entry in row["gold_manifest"]["elided"]:
            assert verify_manifest_entry(entry, raw_lines), \
                (row["id"], entry)
        keys = [e["recovery_key"]
                for e in row["gold_manifest"]["elided"]]
        assert len(keys) == len(set(keys)), row["id"]
        assert all(re.match(r"^R\d{3}$", k) for k in keys), row["id"]
    # mean gold ratio per split
    for rows in (rows_train, rows_eval):
        mean_ratio = sum(token_count(r["gold_compressed"])
                         / token_count(r["raw_output"])
                         for r in rows) / len(rows)
        assert mean_ratio <= 0.40, mean_ratio
    # disjointness across splits
    def lines(rows, key):
        out = set()
        for r in rows:
            out.update(r[key])
        return out
    assert not (lines(rows_train, "failure_lines")
                & lines(rows_eval, "failure_lines")), "failure overlap"
    assert not (lines(rows_train, "anomaly_lines")
                & lines(rows_eval, "anomaly_lines")), "anomaly overlap"
    raw_train = {r["raw_output"] for r in rows_train}
    raw_eval = {r["raw_output"] for r in rows_eval}
    assert not (raw_train & raw_eval), "raw overlap"
    assert len(raw_train) == len(rows_train), "dup train raw"
    assert len(raw_eval) == len(rows_eval), "dup eval raw"
    # no eval failure line leaks into any train raw log (substring)
    for fl in lines(rows_eval, "failure_lines"):
        assert all(fl not in t for t in raw_train), fl
    for fl in lines(rows_eval, "anomaly_lines"):
        assert all(fl not in t for t in raw_train), fl


def build_all():
    train, ev = [], []
    for kind in ("pytest", "build", "json"):
        for i in range(100):
            train.append(make_row("train", kind, i))
        for i in range(20):
            ev.append(make_row("eval", kind, i))
    verify(train, ev)
    return train, ev


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true",
                    help="allow overwriting data/eval.jsonl (voids freeze)")
    args = ap.parse_args()
    eval_path = DATA / "eval.jsonl"
    if eval_path.exists() and not args.regenerate:
        print("data/eval.jsonl exists; refusing to overwrite without "
              "--regenerate (regeneration voids the frozen manifest)")
        return 1
    train, ev = build_all()
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "train.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with open(eval_path, "w") as f:
        for r in ev:
            f.write(json.dumps(r) + "\n")
    for name, rows in (("train", train), ("eval", ev)):
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        n_fail = sum(len(r["failure_lines"]) for r in rows)
        n_anom = sum(len(r["anomaly_lines"]) for r in rows)
        mean_ratio = sum(token_count(r["gold_compressed"])
                         / token_count(r["raw_output"])
                         for r in rows) / len(rows)
        print("%s: %d rows %s | failure lines %d | anomaly lines %d | "
              "mean gold token ratio %.3f | sha256 %s"
              % (name, len(rows), kinds, n_fail, n_anom, mean_ratio,
                 sha256_file(DATA / ("%s.jsonl" % name))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
