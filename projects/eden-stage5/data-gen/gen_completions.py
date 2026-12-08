"""Round-2 generation: 2 tuned + 2 base completions per prompt.

Reads prompts.jsonl, and for each prompt calls the tuned vLLM server
(n=2) and the base vLLM server (n=2) with the PINNED sampling
(temperature 0.8, top_p 0.95, max_tokens 256, enable_thinking=False).
Completions are ordered [tuned, tuned, base, base] so the dataset's
rewards list aligns. Concurrent via a thread pool (default 16 workers).
Resumable: prompts already present in the output file are skipped.

Seeds are deterministic per group: tuned seed = 10000 + group_index,
base seed = 20000 + group_index (group_index = 0-based row in
prompts.jsonl). Distinct from round 1's generation.

Usage:
  python3 gen_completions.py --prompts /home/ubuntu/stage5-round2/prompts.jsonl \
      --tuned-url http://127.0.0.1:8126/v1 --tuned-model tuned-nemotron-v1 \
      --base-url http://127.0.0.1:8124/v1 --base-model nemotron-3.5-lightning \
      --out /home/ubuntu/stage5-round2/completions.jsonl --workers 16
"""
import argparse, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

def call(url, model, messages, n, seed):
    body = {
        "model": model, "messages": messages,
        "temperature": 0.8, "top_p": 0.95, "max_tokens": 256,
        "n": n, "seed": int(seed),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    choices = payload.get("choices", [])
    if len(choices) != n:
        raise RuntimeError(f"expected {n} choices, got {len(choices)}: {payload!r}")
    return [c["message"]["content"] for c in choices]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--tuned-url", required=True)
    ap.add_argument("--tuned-model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(args.prompts)]
    done = set()
    try:
        with open(args.out) as f:
            for line in f:
                done.add(json.loads(line)["group_id"])
    except FileNotFoundError:
        pass
    todo = [(i, r) for i, r in enumerate(prompts) if r["group_id"] not in done]
    print(f"{len(prompts)} prompts, {len(done)} already done, {len(todo)} to generate")
    t0 = time.time()

    def gen(item):
        i, r = item
        tuned = call(args.tuned_url, args.tuned_model, r["prompt"], 2, 10000 + i)
        base = call(args.base_url, args.base_model, r["prompt"], 2, 20000 + i)
        return {"group_id": r["group_id"], "completions": tuned + base}

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(gen, it): it for it in todo}
        n = 0
        for fut in as_completed(futs):
            res = fut.result()
            results[res["group_id"]] = res
            n += 1
            if n % 100 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(todo)} groups in {el:.0f}s ({n/el:.2f} groups/s)", flush=True)
    with open(args.out, "a") as f:
        for r in prompts:
            if r["group_id"] in results:
                f.write(json.dumps(results[r["group_id"]], sort_keys=True) + "\n")
    el = time.time() - t0
    print(f"generated {len(results)} groups ({len(results)*4} completions) in {el:.0f}s")

if __name__ == "__main__":
    main()
