#!/usr/bin/env bash
# Smoke test for the running RSInfer engine (run inside the container, or on the host
# against the mapped port).
#
#   docker compose -f deploy/docker/docker-compose.yml exec rsinfer \
#       bash deploy/docker/smoke_test.sh
set -euo pipefail

A="${REPO:-/opt/rsinfer}/deploy/bin/rsinfer"
PORT="${PORT:-8088}"
URL="http://127.0.0.1:${PORT}"

echo "== status =="
"$A" status || true

echo
echo "== /health =="
curl -sS "${URL}/health" && echo || echo "(no /health)"

echo
echo "== chat =="
"$A" chat "用一句话说明什么是混合线性注意力。" || true

echo
echo "== completions (non-streaming, via HTTP) =="
curl -sS "${URL}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"YJ/Qwen3.8","prompt":"The capital of France is","max_tokens":16}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["text"])' 2>/dev/null \
  || echo "(completions request failed)"
