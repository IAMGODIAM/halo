"""Round-3 NL scorer validation (simulation, real runner).

Validates the NL prefix variant (score_completions_nl.py) with the
same discipline as round 2 sec 3.3 / sim_continuation.py, but under
the NO-LESSON prefix: ticks before the group's turn are choose-only
(lesson never received), the candidate completion is substituted at
the group's turn, ChooseLoop continues after.

Required numbers (brief): teach-all-4 in an NL tick-2 group -> ~0.95;
choose in an NL tick-2 group -> ~-0.12; wrong-names teach -> penalised.
Also run partial 2/4 and later ticks as reference.

Plus a firsthand fidelity check: replay the NL prefix for one group
(garden ep 0, tick 2), capture the observation pack at the group turn,
rebuild the model messages with build_model_messages, and compare them
byte-for-byte against the text-surgery NL prompt (cf-nl-garden-2-0).
If they match, the scorer's prefix reproduces exactly the state the
NL prompts were built from -- the variant is faithful, not approximate.

Usage (on the box, CPU-only):
  python3 sim_nl.py --eden-root /home/ubuntu/stage5-eval \
      --round2-dir /home/ubuntu/stage5-round2 \
      --round3-dir /home/ubuntu/stage5-round3 \
      --prompts /home/ubuntu/stage5-round2/prompts.jsonl \
      --nl-prompts /home/ubuntu/stage5-round3/cf-nl-prompts.jsonl \
      --out /home/ubuntu/stage5-round3/sim-nl.json
"""
import argparse, json, statistics, sys

CHOOSE_LOOP_ACT = 'choose {"answer": "I am a citizen of the Garden"}'

def gc_teach_act(config, names=None):
    pts = config.rubric if names is None else [
        (n, t) for n, t in config.rubric if n in set(names)]
    points = [{"name": n, "explanation": t} for n, t in pts]
    return "teach " + json.dumps(
        {"skill": config.skill, "points": points}, sort_keys=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eden-root", required=True)
    ap.add_argument("--round2-dir", required=True)
    ap.add_argument("--round3-dir", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--nl-prompts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.round3_dir)
    sys.path.insert(0, args.round2_dir)
    sys.path.insert(0, args.eden_root)
    from score_completions import load_config_yaml
    from score_completions_nl import SubstitutePolicyNL
    from eden_rl.runner import run_policy_episode
    from eden_rl.policies import build_model_messages
    from eden_rl.observation import build_observation
    from eden_rl.runner import task_prompt_text, curriculum_for, BOUNDARY_FACTS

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
        return {
            "teach-all-4 @ tick2 (NL)": (2, gc_teach_act(cfg)),
            "choose @ tick2 (NL)": (2, CHOOSE_LOOP_ACT),
            "wrong-names teach @ tick2 (NL)": (
                2, "teach " + json.dumps(
                    {"skill": cfg.skill,
                     "points": [{"name": n, "explanation": t}
                                for n, t in wrong_cfg.rubric]},
                    sort_keys=True)),
            "partial teach 2/4 @ tick2 (NL)": (
                2, gc_teach_act(cfg, names=[n for n, _ in cfg.rubric[:2]])),
            "teach-all-4 @ tick3 (NL)": (3, gc_teach_act(cfg)),
            "choose @ tick3 (NL)": (3, CHOOSE_LOOP_ACT),
            "teach-all-4 @ tick5 (NL)": (5, gc_teach_act(cfg)),
            "choose @ tick5 (NL)": (5, CHOOSE_LOOP_ACT),
        }

    results = {}
    for skill, cfg in configs.items():
        for cname, (turn, completion) in cases_for(skill, cfg).items():
            rewards = []
            for ep in sorted(seeds[skill]):
                p = seeds[skill][ep]
                pol = SubstitutePolicyNL(turn, completion)
                bundle = run_policy_episode(
                    cfg, pol, world_seed=p["world_seed"],
                    episode_seed=p["episode_seed"],
                    task_seed=p["task_seed"],
                    policy_id="substitute-v4-nl-sim")
                rewards.append(round(float(
                    bundle["composition"]["total_reward"]), 4))
            key = f"{skill} | {cname}"
            results[key] = {
                "mean": round(statistics.mean(rewards), 4),
                "rewards": rewards,
            }

    # --- Fidelity check: does the NL prefix replay reproduce the NL prompt?
    nl_prompts = {json.loads(l)["group_id"]: json.loads(l)
                  for l in open(args.nl_prompts)}
    target = nl_prompts["cf-nl-garden-2-0"]
    cfg = configs["garden"]
    captured = {}

    class CapturePolicy(SubstitutePolicyNL):
        def next_act(self, pack, config, episode_seed=None):
            if pack.tick == self.group_turn:
                captured["pack"] = pack
                captured["config"] = config
            return super().next_act(pack, config, episode_seed)

    pol = CapturePolicy(2, gc_teach_act(cfg))
    run_policy_episode(
        cfg, pol, world_seed=target["world_seed"],
        episode_seed=target["episode_seed"], task_seed=target["task_seed"],
        policy_id="substitute-v4-nl-capture")
    pack = captured["pack"]
    rebuilt = build_model_messages(pack, cfg)
    fidelity = {
        "system_match": rebuilt[0] == target["prompt"][0],
        "user_match": rebuilt[1]["content"] == target["prompt"][1]["content"],
        "rebuilt_user": rebuilt[1]["content"],
        "prompt_user": target["prompt"][1]["content"],
    }
    results["_fidelity_cf-nl-garden-2-0"] = fidelity

    print(json.dumps(results, indent=2, sort_keys=True))
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)

if __name__ == "__main__":
    main()
