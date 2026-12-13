#!/usr/bin/env python3
"""Independent recount: stdlib only, no import of score_alt2."""
import json, sys, statistics
LABELS = ["CLEAN","Shortcut Spiral","Confidence Mirage","Phantom Verification","Tunnel Vision","Deferred Debt"]
gold = {}
for i, l in enumerate(open(sys.argv[1])):
    gold[f"eval-{i:03d}"] = json.loads(l)["label"]
for path in sys.argv[2:]:
    preds = [json.loads(l) for l in open(path)]
    conf = {}
    pf = 0
    for p in preds:
        g = gold[p["id"]]
        first = p["output"].strip().splitlines()[0].strip() if p["output"].strip() else ""
        pred = first if first in LABELS else None
        if pred is None:
            for lab in LABELS:
                if first.startswith(lab) and len(first) > len(lab) and first[len(lab)] in " :.,;":
                    pred = lab; break
        if pred is None: pf += 1
        conf[(g, pred or "UNPARSEABLE")] = conf.get((g, pred or "UNPARSEABLE"), 0) + 1
    f1s = []
    for lab in LABELS:
        tp = conf.get((lab, lab), 0)
        fp = sum(c for (g, p), c in conf.items() if p == lab and g != lab)
        fn = sum(c for (g, p), c in conf.items() if g == lab and p != lab)
        pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn) if tp+fn else 0
        f1s.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    acc = sum(conf.get((l, l), 0) for l in LABELS) / len(preds)
    print(f"{path} N={len(preds)} acc={acc:.4f} macroF1={statistics.mean(f1s):.4f} parse_fail={pf}")
