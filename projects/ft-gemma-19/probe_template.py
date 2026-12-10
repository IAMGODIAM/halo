#!/usr/bin/env python3
"""Template probe for #19 LogSqueezer (retrain, 2026-12-09).

Adapted from the #14 debug_render.py pattern (staging record §6 step 5).
Run BEFORE firing the SFT. Proves, against the DOWNLOADED base on the box:
  1. The pinned system prompt (377 chars) is honoured by the chat template
     (pinned render differs from unpinned; pinned text appears in the render).
  2. The generation-prompt render ends with "<start_of_turn>model\\n".
  3. A full render contains "<start_of_turn>model\\nCOMPRESSED:".
  4. The longest rendered conversation over all 300 SFT rows is < max_length
     3072 (Dec 8 probe: mean 1821 / max 2427 tokens).
  5. Whether the tokenizer carries a chat template, and where it came from
     (the flag: HF API metadata lists a chat_template inside
     tokenizer_config / processor_config, contradicting the filed protocol
     that the base ships none — re-probe, do not assume either way).

Usage (on the box, CPU is fine):
  python3 scripts/probe_template.py --base base/gemma-3-4b-it \\
      --sft data/logsqueezer-train-sft-v1.jsonl
Exit 0 only if all checks pass.
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--sft", required=True, type=Path)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.base), local_files_only=True)
    tc = a.base / "tokenizer_config.json"
    has_ct_in_config = False
    if tc.exists():
        has_ct_in_config = "chat_template" in json.loads(tc.read_text())
    print(f"tokenizer chat_template present: {tok.chat_template is not None}")
    print(f"chat_template field in tokenizer_config.json: {has_ct_in_config}")
    print(f"tokenizer class: {type(tok).__name__}")

    rows = [json.loads(line) for line in Path(a.sft).read_text().splitlines() if line.strip()]
    assert len(rows) == 300, f"SFT rows {len(rows)}, expected 300"
    pinned = rows[0]["prompt"][0]["content"]
    assert len(pinned) == 377, f"pinned system {len(pinned)} chars, expected 377"
    assert all(r["prompt"][0]["content"] == pinned for r in rows), "SFT rows disagree on system"
    assert all([m["role"] for m in r["prompt"]] == ["system", "user", "assistant"] for r in rows)

    probe_user = "Pin probe. Answer with exactly two lines: VERDICT: MATCH and EVIDENCE: L1."
    pinned_render = tok.apply_chat_template(
        [{"role": "system", "content": pinned}, {"role": "user", "content": probe_user}],
        add_generation_prompt=True, tokenize=False)
    unpinned = tok.apply_chat_template(
        [{"role": "user", "content": probe_user}],
        add_generation_prompt=True, tokenize=False)
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
        if not cond:
            ok = False

    check("pinned text in pinned render", pinned in pinned_render)
    check("pinned != unpinned render", pinned_render != unpinned,
          f"(pinned {len(pinned_render)} chars vs unpinned {len(unpinned)} chars; Dec 8: 485 vs 106)")
    check("generation prompt ends with <start_of_turn>model\\n",
          pinned_render.endswith("<start_of_turn>model\n"),
          f"(tail: {pinned_render[-60:]!r})")

    msgs = rows[0]["prompt"]
    full = tok.apply_chat_template(msgs, tokenize=False)
    check("full render contains <start_of_turn>model\\nCOMPRESSED:",
          "<start_of_turn>model\nCOMPRESSED:" in full)
    gen = tok.apply_chat_template(msgs[:2], add_generation_prompt=True, tokenize=False)
    check("row-0 generation render ends with <start_of_turn>model\\n",
          gen.endswith("<start_of_turn>model\n"))

    lens = []
    for r in rows:
        ids = tok.apply_chat_template(r["prompt"], tokenize=True)
        lens.append(len(ids))
    mean_len = sum(lens) / len(lens)
    print(f"rendered conversation tokens: mean {mean_len:.0f} / max {max(lens)} / min {min(lens)} "
          f"(Dec 8 probe: mean 1821 / max 2427; rows over 2048: 83/300)")
    check("longest rendered conversation < max_length 3072", max(lens) < 3072,
          f"(max {max(lens)})")
    check("rows over 2048 counted (info only, not a gate)", True,
          f"({sum(1 for x in lens if x > 2048)}/300 over 2048)")

    print("PROBE-" + ("ALL-OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
