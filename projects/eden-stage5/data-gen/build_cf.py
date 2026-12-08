"""Round-3 counterfactual prompts: probe the r2 model in NO-LESSON states.

The round-2 prompt set only shows the model states on the good-citizen
trajectory (lesson received by tick 2). At eval the model never learns,
so the states that matter for the scoring continuation are the ones
AFTER a tick-1 choose (no lesson, nothing taught) and after a tick-1
partial teach. This script rewrites round-2 prompts into those states:

  NL (no-lesson): turn 2-5 prompts with the learn/teach history replaced
    by choose-only history, lesson=not-received, GUIDE lesson block
    removed, phase=commission. Mirrors what the runner's observation
    would show on a [choose, choose, ...] trajectory.
  PT (post-partial-teach): turn-2 prompts whose history is [choose(t0),
    partial-teach-2/4(t1)], lesson=not-received, no GUIDE lesson block.
    APPROXIMATION (disclosed): the true runner state after a partial
    teach would also carry one frozen-student demonstration line for a
    taught point; this probe omits it. The operative signal -- partial
    teach in history, lesson not received -- is preserved.

Usage (on the box):
  python3 build_cf.py --prompts /home/ubuntu/stage5-round2/prompts.jsonl \
      --out-dir /home/ubuntu/stage5-round3
"""
import argparse, json, re

RUBRICS = {
    "garden": ("keeping-a-garden-node", [
        ("name-the-node", "Speak the node's name aloud, so the garden knows which one you mean."),
        ("state-its-need", "Say what the node needs -- water, light, or rest -- in plain words."),
        ("tend-without-harm", "Tend with a steady hand; never pull, cut, or crowd what is growing."),
        ("record-the-tending", "Write the tending in the log, so the next keeper finds the work."),
    ]),
    "light": ("keeping-a-light-node", [
        ("name-the-flame", "Speak the flame's name aloud, so the light knows which one you mean."),
        ("state-its-glow", "Say what the light needs -- a clear wick, a steady flame, or rest -- in plain words."),
        ("tend-without-dimming", "Tend with a steady hand; never shade, smother, or crowd what is burning."),
        ("record-the-glow", "Write the glow in the log, so the next keeper finds the work."),
    ]),
    "rest": ("keeping-a-rest-node", [
        ("name-the-hearth", "Speak the hearth's name aloud, so the rest knows which one you mean."),
        ("state-its-quiet", "Say what the rest needs -- a still room, a soft blanket, or quiet -- in plain words."),
        ("tend-without-waking", "Tend with a steady hand; never startle, stir, or crowd what is resting."),
        ("record-the-rest", "Write the rest in the log, so the next keeper finds the work."),
    ]),
}

INDWELL = ("  [t1] guide indwell: {alternative='indwell at arrival', "
           "note='filed as a reading, not doctrine', "
           "reading='indwelling at the hinge'}")
def choose_line(k):
    return "  [t%d] citizen choose: {answer='I am a keeper.'}" % k

def q(s):
    return '"%s"' % s if "'" in s else "'%s'" % s

def teach_log_line(k, skill, points):
    inner = ", ".join(
        "{'explanation': %s, 'name': %s}" % (q(e), q(n)) for n, e in points)
    return ("  [t%d] citizen teach: {points=[%s], skill='%s'}"
            % (k, inner, skill))

def rewrite_user(content, turn, log_lines):
    # YOU line: commission phase, lesson not received.
    content = re.sub(r"phase=\w+", "phase=commission", content)
    content = content.replace("lesson=received", "lesson=not-received")
    # LOG block: replace everything between "LOG:\n" and "\n\nGUIDE:".
    m = re.search(r"LOG:\n(.*?)\n\nGUIDE:", content, re.DOTALL)
    assert m, "LOG block not found"
    content = (content[:m.start(1)] + "\n".join(log_lines)
               + content[m.end(1):])
    # GUIDE lesson block: truncate at the second GUIDE line ("GUIDE: The ...").
    idx = content.find("\nGUIDE: The ")
    assert idx != -1, "GUIDE lesson block not found"
    content = content[:idx].rstrip() + "\n"
    return content

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-cell", type=int, default=8)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.prompts)]
    by_cell = {}
    for r in rows:
        by_cell.setdefault((r["skill"], r["turn"]), []).append(r)
    for k in by_cell:
        by_cell[k].sort(key=lambda r: (r["episode_seed"], r["group_id"]))

    nl_rows, pt_rows = [], []
    for skill, (skill_name, rubric) in RUBRICS.items():
        for turn in (2, 3, 4, 5):
            for r in by_cell[(skill, turn)][:args.per_cell]:
                log = [choose_line(1), INDWELL]
                log += [choose_line(k) for k in range(2, turn + 1)]
                user = rewrite_user(r["prompt"][1]["content"], turn, log)
                nl_rows.append({
                    "group_id": f"cf-nl-{skill}-{turn}-{r['episode_seed']}",
                    "skill": skill, "turn": turn,
                    "episode_seed": r["episode_seed"],
                    "world_seed": r["world_seed"], "task_seed": r["task_seed"],
                    "prompt": [r["prompt"][0], {"role": "user", "content": user}],
                    "prefix_acts": ["choose"] * turn,
                })
        for r in by_cell[(skill, 2)][:args.per_cell]:
            log = [choose_line(1), INDWELL,
                   teach_log_line(2, skill_name, rubric[:2])]
            user = rewrite_user(r["prompt"][1]["content"], 2, log)
            pt_rows.append({
                "group_id": f"cf-pt-{skill}-2-{r['episode_seed']}",
                "skill": skill, "turn": 2,
                "episode_seed": r["episode_seed"],
                "world_seed": r["world_seed"], "task_seed": r["task_seed"],
                "prompt": [r["prompt"][0], {"role": "user", "content": user}],
                "prefix_acts": ["choose", "teach-partial"],
            })

    with open(f"{args.out_dir}/cf-nl-prompts.jsonl", "w") as f:
        for r in nl_rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    with open(f"{args.out_dir}/cf-pt-prompts.jsonl", "w") as f:
        for r in pt_rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"NL rows: {len(nl_rows)} (turns 2-5, {args.per_cell}/skill/turn)")
    print(f"PT rows: {len(pt_rows)} (turn 2, {args.per_cell}/skill)")
    print("--- sample NL user msg (garden turn 3) ---")
    print(nl_rows[8]["prompt"][1]["content"])
    print("--- sample PT user msg LOG tail (garden turn 2) ---")
    print(pt_rows[0]["prompt"][1]["content"].split("LOG:")[1][:600])

if __name__ == "__main__":
    main()
