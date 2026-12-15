"""Measure streamed /v1/completions with the same recorded prompts on either engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Sample:
    prompt_hash: str
    prompt_tokens: int
    completion_tokens: int
    ttft: float
    tpot: float | None
    latency: float


@dataclass(frozen=True)
class Round:
    seconds: float
    output_tokens_per_second: float
    prompt_tokens_per_second: float | None
    requests: list[Sample]


def complete(endpoint: str, model: str, prompt: str, max_tokens: int, timeout: float) -> Sample:
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "seed": 0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    request = Request(endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first: float | None = None
    last: float | None = None
    done = False
    input_count = 0
    output_count = 0
    with urlopen(request, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            if error := event.get("error"):
                raise RuntimeError(f"completion failed: {error}")
            if any(choice.get("text") for choice in event.get("choices", [])):
                last = time.perf_counter()
                first = last if first is None else first
            if usage := event.get("usage"):
                input_count = int(usage["prompt_tokens"])
                output_count = int(usage["completion_tokens"])
    end = time.perf_counter()
    if not done or not input_count or output_count != max_tokens or first is None or last is None:
        raise RuntimeError(f"incomplete stream: done={done}, prompt={input_count}, output={output_count}/{max_tokens}")
    return Sample(hashlib.sha256(prompt.encode()).hexdigest(), input_count, output_count, first - start,
                  (last - first) / (output_count - 1) if output_count > 1 else None, end - start)


def percentiles(times: list[float]) -> dict[str, float]:
    ordered = sorted(times)
    return {"p50": statistics.median(ordered), "p95": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def run_round(args: argparse.Namespace, prompts: list[str]) -> Round:
    endpoint = args.url.rstrip("/") + "/v1/completions"
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
        results = list(executor.map(lambda text: complete(endpoint, args.model, text, args.output_tokens, args.timeout),
                                    prompts))
    elapsed = time.perf_counter() - start
    if args.input_tokens is not None:
        observed = {sample.prompt_tokens for sample in results}
        if observed != {args.input_tokens}:
            raise RuntimeError(f"expected {args.input_tokens} prompt tokens, got {sorted(observed)}")
    prompt_rate = sum(s.prompt_tokens for s in results) / elapsed if args.output_tokens == 1 else None
    return Round(elapsed, sum(s.completion_tokens for s in results) / elapsed, prompt_rate, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSON list of rendered prompt strings")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--input-tokens", type=int, help="expected input length reported by the server")
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    if min(args.concurrency, args.output_tokens, args.rounds, args.timeout) <= 0 or args.warmup_rounds < 0:
        parser.error("concurrency, output tokens, rounds and timeout must be positive; warm-up rounds must be nonnegative")
    if args.input_tokens is not None and args.input_tokens <= 0:
        parser.error("input tokens must be positive")
    content = args.prompts.read_bytes()
    prompts = json.loads(content)
    if not isinstance(prompts, list) or any(not isinstance(p, str) or not p for p in prompts):
        parser.error("prompts must be a JSON list of non-empty strings")
    required = (args.warmup_rounds + args.rounds) * args.concurrency
    if len(prompts) < required:
        parser.error(f"provide at least {required} different prompts including warm-up")
    measured = args.warmup_rounds * args.concurrency
    for i in range(0, measured, args.concurrency):
        run_round(args, prompts[i:i + args.concurrency])
    rounds = [run_round(args, prompts[i:i + args.concurrency]) for i in range(measured, required, args.concurrency)]
    samples = [sample for round_ in rounds for sample in round_.requests]
    ttft = [sample.ttft for sample in samples]
    tpot = [sample.tpot for sample in samples if sample.tpot is not None]
    prompt_rates = [r.prompt_tokens_per_second for r in rounds if r.prompt_tokens_per_second is not None]
    print(json.dumps({"model": args.model, "prompt_manifest_sha256": hashlib.sha256(content).hexdigest(),
                      "concurrency": args.concurrency, "output_tokens": args.output_tokens,
                      "expected_input_tokens": args.input_tokens,
                      "warmup_rounds": args.warmup_rounds,
                      "rounds": [asdict(round_) for round_ in rounds],
                      "median_output_tokens_per_second": statistics.median(r.output_tokens_per_second for r in rounds),
                      "median_prompt_tokens_per_second": statistics.median(prompt_rates) if prompt_rates else None,
                      "ttft_seconds": percentiles(ttft), "tpot_seconds": percentiles(tpot) if tpot else None}, indent=2))


if __name__ == "__main__":
    main()
