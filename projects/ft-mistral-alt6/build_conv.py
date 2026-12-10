#!/usr/bin/env python3
"""Build the conversational SFT file for alt6 Harden (ft-mistral).

Frozen rows are plain {"code": ..., "label": [...], "missing": [...]}.
Halo's conversation_field: prompt iterates a plain string (the #02 crash),
so convert to the proven {"prompt": [{user}, {assistant}]} shape.
The user turn carries the INSTRUCTION (byte-identical to eval.py) + the
frozen code verbatim; the assistant turn is the exact checklist set in
canonical order (authz, indexes, rate_limit, monitoring) or "none".

The frozen train.jsonl is untouched. Audit map records per-row checks.
"""
import json
import sys
from pathlib import Path

ITEMS = ["authz", "indexes", "rate_limit", "monitoring"]

INSTRUCTION = (
    "Audit the code sample below against the 4-item production-readiness "
    "checklist: authz, indexes, rate_limit, monitoring. Reply with exactly "
    "the checklist items present, comma-separated in this order (authz, "
    "indexes, rate_limit, monitoring), or the single word none if none "
    "are present."
)


def completion(label):
    present = [i for i in ITEMS if i in set(label)]
    return ", ".join(present) if present else "none"


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("train.jsonl")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("train-conv.jsonl")
    audit_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("train-conv-audit.json")
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    out, audit = [], {"source": src.name, "rows": len(rows), "checks": {}}
    n_code_ok = n_label_ok = n_completion_ok = 0
    for r in rows:
        code = r["code"]
        user = INSTRUCTION + "\n\nCode:\n" + code
        comp = completion(r["label"])
        out.append({"prompt": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": comp}]})
        if user.endswith(code):
            n_code_ok += 1
        if set(comp.split(", ")) == set(r["label"]) or (comp == "none" and r["label"] == []):
            n_label_ok += 1
        if comp in ("none",) or all(x in ITEMS for x in comp.split(", ")):
            n_completion_ok += 1
    audit["checks"] = {
        "code_preserved_byte_for_byte": n_code_ok,
        "label_set_preserved": n_label_ok,
        "completion_valid": n_completion_ok,
    }
    dst.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f"converted {len(out)} rows -> {dst}")
    print(json.dumps(audit["checks"], indent=2))
    assert n_code_ok == len(rows) and n_label_ok == len(rows) and n_completion_ok == len(rows)
    print("CONVERT-OK")


if __name__ == "__main__":
    main()
