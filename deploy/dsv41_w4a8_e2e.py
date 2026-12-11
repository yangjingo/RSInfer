"""Start RSInfer, exercise its streaming HTTP endpoint, then stop the smoke engine."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TOKENS = 16
MODEL = "ds1017-smoke"
PROMPT = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10"


def check_stream(lines: list[str]) -> dict[str, Any]:
    payloads = [line[6:] for line in lines if line.startswith("data: ")]
    if not payloads or payloads[-1] != "[DONE]":
        raise ValueError("the stream did not finish with [DONE]")
    events = [json.loads(payload) for payload in payloads[:-1]]
    for event in events:
        if "error" in event:
            raise ValueError(f"stream error: {event['error']}")
    if len(events) < 2 or events[-1]["choices"][0]["finish_reason"] != "length":
        raise ValueError("expected streamed chunks and a length finish")
    final = events[-1]
    if final["model"] != MODEL or final["usage"]["completion_tokens"] != TOKENS:
        raise ValueError(f"unexpected model or token count: {final}")
    return {"completion_tokens": TOKENS, "events": len(events), "finish_reason": "length"}


def request_stream(port: int) -> dict[str, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", "/v1/completions", json.dumps({
            "model": MODEL, "prompt": PROMPT, "max_tokens": TOKENS,
            "temperature": 0, "ignore_eos": True, "stream": True,
        }), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200 or not response.getheader("Content-Type", "").startswith("text/event-stream"):
            raise ValueError(f"HTTP {response.status}: {response.read(4096).decode(errors='replace')}")
        return check_stream(response.read().decode().splitlines())
    finally:
        conn.close()


def check_expert(run: Path, expert: str) -> None:
    logs = "\n".join(path.read_text(errors="replace") for path in run.glob("host-a/snapshots/.run/worker-*/log"))
    for shape in ("multi-token", "single-token"):
        marker = f"DS1017 W4A8 smoke: {shape} executed {expert}"
        if marker not in logs.splitlines():
            raise ValueError(f"worker did not report {marker!r}; inspect logs in {run}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, help="local package checkout (defaults to bundled packages)")
    parser.add_argument("--out", required=True, type=Path, help="new fixture and log directory")
    parser.add_argument("--model", type=Path, help="real W4A8 checkpoint; omit for CPU")
    parser.add_argument("--expert", default="", help="exact routed-expert prefix")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--control-host", default="127.0.0.1")
    parser.add_argument("--keep-running", action="store_true", help="keep the engine after successful validation")
    args = parser.parse_args()

    out = args.out.resolve()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "engine"), str(ROOT)))}
    env.setdefault("OMP_NUM_THREADS", "1")
    setup = [sys.executable, str(ROOT / "deploy/dsv41_w4a8_serve_fixture.py"),
             "--out", str(out)]
    if args.packages is not None:
        setup.extend(("--packages", str(args.packages.resolve())))
    if args.model:
        setup.extend(("--model", str(args.model.resolve()), "--expert", args.expert))
    subprocess.run(setup, env=env, cwd=ROOT, check=True)

    fixture = json.loads((out / "fixture.json").read_text())
    if args.model:
        check = [sys.executable, str(ROOT / "deploy/dsv41_w4a8_check.py"),
                 "--model", fixture["checkpoint"]]
        with (out / "checkpoint-inventory.json").open("w") as inventory:
            subprocess.run([*check, "--inspect"], env=env, cwd=ROOT, stdout=inventory, check=True)
        comparison_log = out / "expert-comparison.log"
        with comparison_log.open("w") as log:
            subprocess.run(
                [*check, "--expert", fixture["expert"]],
                env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        print(comparison_log.read_text(), end="", flush=True)
    run = out / "run"
    cli = [sys.executable, str(ROOT / "deploy/rsinfer.py")]
    command = [
        *cli, "serve", str(out / "model"), "--workspace", str(out / "workspace"), "--run", str(run),
        "--device", "npu" if args.model else "cpu", "--name", MODEL,
        "--host", "127.0.0.1", "--port", str(args.port), "--control-host", args.control_host,
        "--cuda-graph", "off", "--page-size", "4", "--max-context", "64", "--max-rows", "1",
        "--token-budget", "32", "--disable-radix-cache", "--set", "state.kv.pages=64",
        "--set", "state.swa.slots=8", "--detach",
    ]
    if args.model:
        command.extend(("--set", f"dsv41.smoke.checkpoint={fixture['checkpoint']}",
                        "--set", f"dsv41.smoke.expert={fixture['expert']}"))
    passed = False
    try:
        subprocess.run(command, env=env, cwd=ROOT, check=True)
        result = request_stream(args.port)
        if args.model:
            check_expert(run, fixture["expert"])
        result.update(device="npu" if args.model else "cpu", expert=fixture["expert"] or None)
        passed = True
    finally:
        if (run / "engine.json").is_file() and not (passed and args.keep_running):
            subprocess.run([*cli, "stop", "--run", str(run)], env=env, cwd=ROOT,
                           check=sys.exc_info()[0] is None)

    summary = json.dumps(result, indent=2)
    (out / "result.json").write_text(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
