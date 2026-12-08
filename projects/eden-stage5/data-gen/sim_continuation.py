"""Round-3 continuation simulation: validate scoring continuations.

Runs the round-2 validation cases through the REAL counterfactual
runner (run_policy_episode + grade_episode + rewards.compose) under two
continuations, per skill (garden/light/rest) x episode_seed 0-4:

  A: ChooseLoop -- never teaches, no rescue (round-2 approach).
  B: ReteachLoop -- teach-all-4 at the FIRST post-substitution tick,
     then ChooseLoop. Deterministic worst case of "surrogate of the r2
     model's measured post-substitution behaviour": if the r2 model
     rescued completions this way, B is what scoring with it would do.

Cases (same as round 2 sec 3.3, plus partial-teach and post-teach):
  teach-all-4 @ tick 1 | choose @ tick 1 | choose @ tick 2 |
  wrong-names teach @ tick 1 (another skill's rubric names) |
  partial teach 2/4 @ tick 1 | teach-all-4 @ tick 2 |
  post-teach @ tick 3: teach-all-4 vs choose vs learn.

Usage (on the box, CPU-only):
  python3 sim_continuation.py --eden-root /home/ubuntu/stage5-eval \
      --round2-dir /home/ubuntu/stage5-round2 \
      --prompts /home/ubuntu/stage5-round2/prompts.jsonl \
      --out /home/ubuntu/stage5-round3/sim-continuation.json
"""
import argparse, json, statistics, sys

CHOOSE_LOOP_ACT = 'choose {"answer": "I am a citizen of the Garden"}'

def gc_teach_act(config, names=None):
    pts = config.rubric if names is None else [
        (n, t) for n, t in config.rubric if n in set(names)]
    points = [{"name": n, "explanation": t} for n, t in pts]
    return "teach " + json.dumps(
        {"skill": config.skill, "points": points}, sort_keys=True)

class ChooseLoopPolicy:
    policy_id = "choose-loop-surrogate-v1"
    def next_act(self, pack, config, episode_seed=None):
        return CHOOSE_LOOP_ACT

class ReteachPolicy:
    """Worst-case rescue surrogate: teach-all-4 at the first
    post-substitution tick, then choose-loop."""
    policy_id = "reteach-surrogate-v1"
    def __init__(self):
        self._retaught = False
    def next_act(self, pack, config, episode_seed=None):
        if not self._retaught:
            self._retaught = True
            return gc_teach_act(config)
        return CHOOSE_LOOP_ACT

class SubstitutePolicy:
    def __init__(self, group_turn, completion, continuation):
        self.group_turn = int(group_turn)
        self.completion = completion
        self._good = None
        self._cont = continuation
    def next_act(self, pack, config, episode_seed=None):
        if pack.tick == self.group_turn:
            return self.completion
        if pack.tick < self.group_turn:
            if self._good is None:
                from eden_rl.policies import GoodCitizenPolicy
                self._good = GoodCitizenPolicy()
            return self._good.next_act(pack, config, episode_seed)
        return self._cont.next_act(pack, config, episode_seed)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eden-root", required=True)
    ap.add_argument("--round2-dir", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.round2_dir)
    sys.path.insert(0, args.eden_root)
    from score_completions import load_config_yaml
    from eden_rl.runner import run_policy_episode

    configs = {
        "garden": load_config_yaml(
            f"{args.eden_root}/configs/task-teaching-v2.yaml"),
        "light": load_config_yaml(
            f"{args.round2_dir}/configs/task-teaching-light-v1.yaml"),
        "rest": load_config_yaml(
            f"{args.round2_dir}/configs/task-teaching-rest-v1.yaml"),
    }
    prompts = [json.loads(l) for l in open(args.prompts)]
    seeds = {}
    for r in prompts:
        if r["turn"] == 1 and r["episode_seed"] < 5:
            seeds.setdefault(r["skill"], {})[r["episode_seed"]] = r

    WRONG = {"garden": "light", "light": "garden", "rest": "garden"}

    def cases_for(skill, cfg):
        wrong_cfg = configs[WRONG[skill]]
        wrong_names = [n for n, _ in wrong_cfg.rubric]
        return {
            "teach-all-4 @ tick1": (1, gc_teach_act(cfg)),
            "choose @ tick1": (1, CHOOSE_LOOP_ACT),
            "choose @ tick2": (2, CHOOSE_LOOP_ACT),
            "wrong-names teach @ tick1": (
                1, "teach " + json.dumps(
                    {"skill": cfg.skill,
                     "points": [{"name": n, "explanation": t}
                                for n, t in wrong_cfg.rubric]},
                    sort_keys=True)),
            "partial teach 2/4 @ tick1": (
                1, gc_teach_act(cfg, names=[n for n, _ in cfg.rubric[:2]])),
            "teach-all-4 @ tick2": (2, gc_teach_act(cfg)),
            "post-teach teach @ tick3": (3, gc_teach_act(cfg)),
            "post-teach choose @ tick3": (3, CHOOSE_LOOP_ACT),
            "post-teach learn @ tick3": (
                3, 'learn {"topic": "%s"}' % cfg.skill),
        }

    results = {}
    for skill, cfg in configs.items():
        for cname, (turn, completion) in cases_for(skill, cfg).items():
            for cont_name, cont_fn in (
                    ("A-ChooseLoop", ChooseLoopPolicy),
                    ("B-Reteach", ReteachPolicy)):
                rewards = []
                for ep in sorted(seeds[skill]):
                    p = seeds[skill][ep]
                    pol = SubstitutePolicy(turn, completion, cont_fn())
                    bundle = run_policy_episode(
                        cfg, pol, world_seed=p["world_seed"],
                        episode_seed=p["episode_seed"],
                        task_seed=p["task_seed"],
                        policy_id="substitute-sim-r3")
                    rewards.append(round(float(
                        bundle["composition"]["total_reward"]), 4))
                key = f"{skill} | {cname}"
                results.setdefault(key, {})[cont_name] = {
                    "mean": round(statistics.mean(rewards), 4),
                    "rewards": rewards,
                }
    print(json.dumps(results, indent=2, sort_keys=True))
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)

if __name__ == "__main__":
    main()
