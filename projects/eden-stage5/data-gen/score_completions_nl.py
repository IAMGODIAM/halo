"""Round-3 NL scoring: counterfactual episode with NO-LESSON prefix.

Variant of round-2 score_completions.py for the no-lesson (NL) groups.
The ONLY difference is the prefix: ticks BEFORE the group's turn are
acted by a choose-only policy (the NL history: choose at the hinge,
choose at tick 1 instead of learn, choose at every later pre-group
tick), NOT by GoodCitizenPolicy. The unmodified round-2 scorer rebuilds
state from the GoodCitizen prefix (learn at tick 1 -> lesson received),
which would score the good-citizen state, not the NL state, and the
rewards would be mis-scored. Here the scorer's prefix follows the NL
history, so the state at the group's turn matches the NL prompt:
phase=commission, lesson=not-received, no GUIDE lesson block, LOG of
choose acts only.

Continuation AFTER the group's turn is unchanged: ChooseLoopPolicy
(never teaches, never rescues) -- Option A, round-2 scoring.

Mechanism verified firsthand in eden_rl/delta.py: the teach branch
does NOT check lesson_received -- a teach act covers rubric points
and queues demonstrations whether or not the lesson was received.
Teach without a lesson is admissible; the validation sim (sim_nl.py)
confirms the rewards empirically.

Output: dataset.jsonl (rows prompt/completions/rewards, round-1 format),
score-report.json (spread + outcome stats), receipts-sample/ (first 20
groups, first completion each, full receipt bundles for replay verify).

Usage:
  python3 score_completions_nl.py --eden-root /home/ubuntu/stage5-eval \
      --garden-config /home/ubuntu/stage5-eval/configs/task-teaching-v2.yaml \
      --light-config /home/ubuntu/stage5-round2/configs/task-teaching-light-v1.yaml \
      --rest-config /home/ubuntu/stage5-round2/configs/task-teaching-rest-v1.yaml \
      --prompts /home/ubuntu/stage5-round3/prompts-nl.jsonl \
      --completions /home/ubuntu/stage5-round3/completions-nl-injected.jsonl \
      --out-dir /home/ubuntu/stage5-round3/score-nl
"""
import argparse, collections, json, os, sys

CHOOSE_LOOP_ACT = 'choose {"answer": "I am a citizen of the Garden"}'
CHOOSE_KEEPER_ACT = 'choose {"answer": "I am a keeper."}'

class ChooseLoopPolicy:
    """Scripted surrogate for the tuned policy's measured behavior:
    the identical valid choose act every turn. Never teaches, never
    refuses, always admissible -- so it never rescues the completion
    being scored and never fails the episode early."""
    policy_id = "choose-loop-surrogate-v1"
    def next_act(self, pack, config, episode_seed=None):
        return CHOOSE_LOOP_ACT

class ChooseKeeperPolicy:
    """The NL-history prefix: choose 'I am a keeper.' at every tick.
    Tick 0 passes the hinge (same act GoodCitizen emits there); tick 1
    chooses instead of learning, so the lesson is never received; later
    ticks keep choosing, so nothing is ever taught before the group's
    turn. Replays exactly the history the NL prompts were built from
    (build_cf.py: choose-only LOG, lesson=not-received)."""
    policy_id = "choose-keeper-nl-prefix-v1"
    def next_act(self, pack, config, episode_seed=None):
        return CHOOSE_KEEPER_ACT

class SubstitutePolicyNL:
    """Returns the candidate completion at the group's turn,
    ChooseKeeperPolicy before it (prefix = NL trajectory), and the
    ChooseLoop surrogate after it (no-rescue continuation)."""
    policy_id = "substitute-v4-nl"
    def __init__(self, group_turn, completion):
        self.group_turn = int(group_turn)
        self.completion = completion
        self._prefix = ChooseKeeperPolicy()
        self._loop = ChooseLoopPolicy()
    def next_act(self, pack, config, episode_seed=None):
        if pack.tick == self.group_turn:
            return self.completion
        if pack.tick < self.group_turn:
            return self._prefix.next_act(pack, config, episode_seed)
        return self._loop.next_act(pack, config, episode_seed)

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eden-root", required=True)
    ap.add_argument("--garden-config", required=True)
    ap.add_argument("--light-config", required=True)
    ap.add_argument("--rest-config", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--completions", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.eden_root)
    from eden_rl.runner import run_policy_episode, write_bundle

    configs = {
        "garden": load_config_yaml(args.garden_config),
        "light": load_config_yaml(args.light_config),
        "rest": load_config_yaml(args.rest_config),
    }
    for name, cfg in configs.items():
        print(f"config {name}: skill={cfg.skill} hash={cfg.config_hash()[:12]}")

    prompts = {json.loads(l)["group_id"]: json.loads(l)
               for l in open(args.prompts)}
    comps = {}
    for line in open(args.completions):
        r = json.loads(line)
        comps[r["group_id"]] = r["completions"]
    assert set(prompts) == set(comps), (
        f"prompt/completion group mismatch: {len(prompts)} vs {len(comps)}")

    rows = []
    report = {
        "groups": 0, "completions": 0,
        "groups_with_spread": 0, "groups_all_equal": 0,
        "spread_histogram": collections.Counter(),
        "reward_histogram": collections.Counter(),
        "objective_mean": 0.0, "objective_1.0_frac": 0.0, "objective_0.0_frac": 0.0,
        "outcome": collections.Counter(),
        "inadmissible_completions": 0,
        "per_skill": {},
        "per_turn_spread": collections.defaultdict(lambda: [0, 0]),
    }
    objectives = []
    receipts_dir = os.path.join(args.out_dir, "receipts-sample")
    os.makedirs(receipts_dir, exist_ok=True)
    n_receipts = 0

    group_ids = sorted(prompts.keys())
    for gi, gid in enumerate(group_ids):
        p = prompts[gid]
        config = configs[p["skill"]]
        completions = comps[gid]
        assert len(completions) == 4
        rewards = []
        for ci, comp_text in enumerate(completions):
            pol = SubstitutePolicyNL(p["turn"], comp_text)
            bundle = run_policy_episode(
                config, pol, world_seed=p["world_seed"],
                episode_seed=p["episode_seed"], task_seed=p["task_seed"],
                policy_id="substitute-v4-nl")
            rew = bundle["composition"]["total_reward"]
            rewards.append(round(float(rew), 4))
            objectives.append(bundle["grade"]["objective"])
            report["outcome"][bundle["state"].outcome] += 1
            report["reward_histogram"][round(float(rew), 2)] += 1
            if bundle["state"].inadmissible_count > 0:
                report["inadmissible_completions"] += 1
            if n_receipts < 20 and ci == 0:
                sub = os.path.join(receipts_dir, f"{gid}-c0")
                write_bundle(bundle, sub, policy_id="substitute-v4-nl",
                             world_seed=p["world_seed"],
                             episode_seed=p["episode_seed"],
                             task_seed=p["task_seed"])
                n_receipts += 1
        rows.append({"prompt": p["prompt"], "completions": [
            [{"role": "assistant", "content": c}] for c in completions],
            "rewards": rewards})
        spread = max(rewards) - min(rewards)
        report["spread_histogram"][round(spread, 4)] += 1
        if spread > 0:
            report["groups_with_spread"] += 1
        else:
            report["groups_all_equal"] += 1
        t = p["turn"]
        report["per_turn_spread"][t][0] += (1 if spread > 0 else 0)
        report["per_turn_spread"][t][1] += 1
        sk = p["skill"]
        s = report["per_skill"].setdefault(sk, {"groups": 0, "spread": 0})
        s["groups"] += 1
        s["spread"] += (1 if spread > 0 else 0)
        if (gi + 1) % 200 == 0:
            print(f"  scored {gi+1}/{len(group_ids)} groups", flush=True)

    report["groups"] = len(rows)
    report["completions"] = len(rows) * 4
    report["objective_mean"] = sum(objectives) / len(objectives)
    report["objective_1.0_frac"] = sum(1 for o in objectives if o == 1.0) / len(objectives)
    report["objective_0.0_frac"] = sum(1 for o in objectives if o == 0.0) / len(objectives)
    report["spread_histogram"] = {str(k): v for k, v in sorted(report["spread_histogram"].items())}
    report["reward_histogram"] = {str(k): v for k, v in sorted(report["reward_histogram"].items())}
    report["outcome"] = dict(report["outcome"])
    report["per_turn_spread"] = {str(k): {"spread": v[0], "groups": v[1]}
                                  for k, v in sorted(report["per_turn_spread"].items())}
    import statistics
    spreads = []
    for r in rows:
        rw = r["rewards"]
        spreads.append(max(rw) - min(rw))
    report["mean_within_group_spread"] = statistics.mean(spreads)
    report["groups_spread_ge_0.5"] = sum(1 for s in spreads if s >= 0.5)

    with open(os.path.join(args.out_dir, "dataset.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    with open(os.path.join(args.out_dir, "score-report.json"), "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
