#!/usr/bin/env python3
"""Measure single-request GLM generation through a running Maya server."""

import argparse
import json
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen


PROMPTS = {
    "python": "Write a Python 3 module implementing a TTL cache with a lock, monotonic expiry, and unittest coverage. Include all code and at least four tests.",
    "prose": "In 550 words, explain how a heat pump transfers heat, why its efficiency changes with outdoor temperature, and what defrost cycles do. Use concrete examples.",
    "html": "Implement a self-contained HTML page with a searchable keyboard-navigable product table. Include CSS, sample rows, and JavaScript. Output the complete file.",
    "json": "Generate a JSON array of 20 museum catalog records. Every record needs id, title, creator, medium, year, and a unique two-sentence description. Return only JSON.",
    "database": "Write a migration plan for moving a busy PostgreSQL application from integer primary keys to UUIDs without interrupting writes. Explain each phase and include example SQL.",
    "types": "Implement a strict TypeScript async worker pool with a bounded queue, lifecycle methods, typed task results, and tests for shutdown and timeout cases.",
}


def measure(url, model, prompt, limit):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": limit,
        "reasoning_effort": "none",
    }
    request = Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)["timings"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18100", help="Maya server URL")
    parser.add_argument("--tokens", type=int, default=192, help="maximum tokens per reply")
    parser.add_argument("--rounds", type=int, default=2, help="repetitions of the six prompts")
    parser.add_argument("--prefix-file", type=Path, help="prepend UTF-8 text to each prompt to test longer contexts")
    args = parser.parse_args()
    if args.tokens < 1 or args.rounds < 1:
        parser.error("--tokens and --rounds must be positive")

    url = args.url.rstrip("/")
    prefix = args.prefix_file.read_text(encoding="utf-8") + "\n\n" if args.prefix_file else ""
    with urlopen(f"{url}/v1/models", timeout=10) as response:
        models = json.load(response)["data"]
    if not models:
        parser.error("Maya has no loaded model")
    model = models[0]["id"]

    measure(url, model, "Explain how a bicycle freewheel works in detail.", 96)
    rates = []
    for round_index in range(args.rounds):
        for name, prompt in PROMPTS.items():
            result = measure(url, model, prefix + prompt, args.tokens)
            rate = result["predicted_per_second"]
            rates.append(rate)
            print(f"{round_index + 1} {name:8} {rate:5.1f} tok/s  "
                  f"{result['predicted_n']:3} output tokens  {result['prompt_ms']:7.1f} ms prefill", flush=True)
    print(f"Mean decode {mean(rates):.1f} tok/s across {len(rates)} requests")


if __name__ == "__main__":
    main()
