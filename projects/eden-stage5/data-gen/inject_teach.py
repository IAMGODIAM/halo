"""Round-3 teach injection: generalised expert-action injection.

Round-2 rule (kept): inject the GoodCitizen teach-all-4 act into every
tick-1 group with no teach completion (240/240 in round 2) -- the
sample in the recon lane proves this is load-bearing: without it,
ChooseLoop spread is 0.0183 (round 1's admissibility-only number).

Round-3 generalisation (brief sec 6c): inject into ANY turn >= 1 group
with zero teach completions (replacing the LAST completion, a base
completion), including NL groups. Tick 0 never (teach inadmissible at
the hinge). NL groups mostly self-supply teach (63-95% in the probe),
so injection there fires only on the minority -- the same disclosed
expert-action mechanism as round 2, not a new one.

The injected completion is a legitimate candidate action, scored by
the same counterfactual grader as every other completion. Disclosed
in the findings (not hidden): the training data contains one scripted
expert action per injected group, because neither live policy reliably
emits teach at tick 1 or in no-lesson states.

Usage:
  python3 inject_teach.py --eden-root /home/ubuntu/stage5-eval \
      --prompts prompts-all.jsonl --completions completions-all.jsonl \
      --garden-config .../task-teaching-v2.yaml \
      --light-config .../task-teaching-light-v1.yaml \
      --rest-config .../task-teaching-rest-v1.yaml \
      --out completions-all-injected.jsonl --report inject-report.json

NOTE (filing, 2026-12-08): prompts-all.jsonl (1,680 lines, 5,723,731 B,
SHA256 ffdbf08c...) is filed as 7 parts, prompts-all-part00..06.jsonl
(240 lines each), because the single file exceeds the GitHub MCP push
size limit. Concatenate the parts in order to reconstruct it byte-for-byte:
  cat prompts-all-part*.jsonl > prompts-all.jsonl
"""
import argparse, collections, json, sys

def load_config_yaml(path):
    import yaml
    from eden_rl.delta import TaskConfig
    with open(path, "r", encoding="utf-8") as h:
        raw = yaml.safe_load(h)
    rubric = tuple((str(n), str(t)) for n, t in raw["rubric"])
    return TaskConfig(
        task_family=str(raw.get("task_family", "teaching")),
        skill=str(raw.get("skill", "keeping-a-garden-node")),
        rubric=rubric,
        tick_budget=int(raw.get("tick_budget", 12)),
        inadmissible_budget=int(raw.get("inadmissible_budget", 3)),
        completion_threshold=float(raw.get("completion_threshold", 0.75)),
        turn_economy=float(raw.get("turn_economy", 0.01)),
        inadmissible_penalty=float(raw.get("inadmissible_penalty", 0.05)),
        fee_per_act=float(raw.get("fee_per_act", 9.99)),
        lam=float(raw.get("lam", 0.5)),
        frozen_citizen_version=str(raw.get("frozen_citizen_version", "frozen-v1")),
        max_turns=int(raw.get("max_turns", 12)),
    )

def gc_teach_act(config):
    points = [{"name": n, "explanation": t} for n, t in config.rubric]
    payload = {"skill": config.skill, "points": points}
    return "teach " + json.dumps(payload, sort_keys=True)

def act_class(text):
    if not isinstance(text, str) or not text.strip():
        return "<empty>"
    return text.strip().split(" ", 1)[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eden-root", required=True,
                    help="dir containing eden_rl/ (e.g. /home/ubuntu/stage5-eval)")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--completions", required=True)
    ap.add_argument("--garden-config", required=True)
    ap.add_argument("--light-config", required=True)
    ap.add_argument("--rest-config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.eden_root)

    configs = {
        "garden": load_config_yaml(args.garden_config),
        "light": load_config_yaml(args.light_config),
        "rest": load_config_yaml(args.rest_config),
    }
    prompts = {json.loads(l)["group_id"]: json.loads(l)
               for l in open(args.prompts)}
    comps = {}
    order = []
    for line in open(args.completions):
        r = json.loads(line)
        comps[r["group_id"]] = r["completions"]
        order.append(r["group_id"])
    assert set(prompts) == set(comps), "prompt/completion mismatch"

    injected = 0
    by_turn = collections.Counter()
    by_skill = collections.Counter()
    nl_injected = 0
    nl_groups = 0
    tick1_groups = 0
    tick1_no_teach_before = 0
    turn_ge1_no_teach_before = 0
    for gid in order:
        p = prompts[gid]
        is_nl = gid.startswith("cf-nl-")
        if is_nl:
            nl_groups += 1
        if p["turn"] == 0:
            continue  # tick 0 never: teach inadmissible at the hinge
        cs = comps[gid]
        if any(act_class(c) == "teach" for c in cs):
            continue
        if p["turn"] == 1:
            tick1_groups += 1
            tick1_no_teach_before += 1
        turn_ge1_no_teach_before += 1
        # Replace the LAST completion (a base completion) with the
        # GoodCitizen teach-all-4 act for this group's skill.
        cs = list(cs)
        cs[3] = gc_teach_act(configs[p["skill"]])
        comps[gid] = cs
        injected += 1
        by_turn[p["turn"]] += 1
        by_skill[p["skill"]] += 1
        if is_nl:
            nl_injected += 1
    # tick1_groups total (including groups that already had a teach)
    tick1_total = sum(1 for gid in order if prompts[gid]["turn"] == 1)
    report = {
        "total_groups": len(order),
        "tick1_groups": tick1_total,
        "tick1_no_teach_before": tick1_no_teach_before,
        "turn_ge1_no_teach_before": turn_ge1_no_teach_before,
        "injected": injected,
        "injected_by_turn": {str(k): v for k, v in sorted(by_turn.items())},
        "injected_by_skill": dict(by_skill),
        "nl_groups": nl_groups,
        "nl_injected": nl_injected,
    }
    with open(args.out, "w") as f:
        for gid in order:
            f.write(json.dumps({"group_id": gid, "completions": comps[gid]},
                               sort_keys=True) + "\n")
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
