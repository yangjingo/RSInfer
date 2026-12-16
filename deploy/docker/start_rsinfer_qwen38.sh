#!/usr/bin/env bash
# Serve Qwen3.8 with RSInfer inside the container.
#
# Mirrors the vLLM reference at /mnt2/y00842095/vllm/start_vlm_qwen.sh, with the flags
# mapped onto `rsinfer serve`. RSInfer has no tensor-parallel flag the way vLLM does:
# `--gpus a,b,c` starts one worker per device (data parallel), and a model family that
# shards weights across ranks does so per its recipe. qwen38's recipe does not shard, so
# this runs DP across the GPUs given; for the first functional check one GPU is enough.
#
# Environment overrides (all optional):
#   RSINFER_WS        workspace for `pkg install`   (default /opt/rsinfer/ws)
#   MODEL_DIR         model directory               (default the 4B hybrid below)
#   SERVED_NAME       served model name             (default YJ/Qwen3.8)
#   GPUS              comma-separated CONTAINER device ids (default 0 — see below)
#   PORT              HTTP port                     (default 8088)
#   WS_PROFILE        --device / --arch / --cuda for `pkg install` (default cuda)
#   SPEC              "1" to enable EAGLE/MTP speculation (default off)
#
# GPU indices are CONTAINER-LOCAL: compose pins host GPUs 4-7 with
# `device_ids: ["4","5","6","7"]`, which the runtime remaps to container indices 0-3.
# Passing a host index (e.g. 4) here would match nothing and the worker dies with
# "torch sees no CUDA device" — use 0..3, or 0 for the single-GPU correctness run.
set -euo pipefail

ulimit -n 65536

REPO=/opt/rsinfer
A="$REPO/deploy/bin/rsinfer"
WS="${RSINFER_WS:-$REPO/ws}"

# Qwen3.5-4B is the small sibling of Qwen3.8-27B on disk: same family (model_type
# qwen3_5), 32 layers, 8.8 GiB of bf16 — it fits one 32 GiB 5090 and exercises the same
# GDN + full-attention path. Point MODEL_DIR at Qwen/Qwen3.8-27B (52 GiB) once the
# smaller run is green; that one needs the GPUs sharded across ranks or a quantized
# checkpoint.
MODEL_DIR="${MODEL_DIR:-/mnt2/y00842095/huggface_models/Qwen/Qwen3.5-4B}"
SERVED_NAME="${SERVED_NAME:-YJ/Qwen3.8}"
GPUS="${GPUS:-0}"
PORT="${PORT:-8088}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Enable the host proxy for `pkg install` if the operator provided it. The host exports
# empty lowercase http_proxy/https_proxy, which override the uppercase names, so clear
# those first and source the file if present.
unset http_proxy https_proxy
if [ -f "$REPO/deploy/docker/proxy.env" ]; then
  # shellcheck disable=SC1091
  . "$REPO/deploy/docker/proxy.env"
fi

echo "== RSInfer environment =="
echo "  python : $("$RSINFER_PYTHON" --version 2>&1)  (RSINFER_PYTHON=${RSINFER_PYTHON:-unset})"
echo "  torch  : $("$RSINFER_PYTHON" -c 'import torch; print(torch.__version__)' 2>&1)"
echo "  gpus   : $GPUS"
echo "  model  : $MODEL_DIR"
echo "  ws     : $WS"
echo "  port   : $PORT"

if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "error: no config.json under $MODEL_DIR (weights not mounted?)" >&2
  exit 1
fi

# 1. Package registry + workspace. The install pulls the model package plus the
#    state/layer/kernel packages it requires and recommends.
#    Skip the whole step when the workspace is already populated (the volume persists).
if [ ! -f "$WS/rsinfer.lock.toml" ]; then
  echo "== installing packages into $WS =="
  "$A" pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages
  "$A" pkg install qwen38 -w "$WS" --mode copy --device cuda
  "$A" pkg verify -w "$WS" || echo "warning: pkg verify reported issues; continuing"
else
  echo "== workspace already installed ($WS/rsinfer.lock.toml present) =="
fi

# 2. Serve. Map from the vLLM reference:
#      --served-model-name         -> --served-model-name
#      --host 0.0.0.0 --port 8088  -> --host 0.0.0.0 --port 8088
#      --tensor-parallel-size 4    -> (no TP; --gpus starts one DP worker per device)
#      --max-model-len 131072      -> --max-context 131072
#      --speculative-config mtp... -> --speculative-algorithm eagle (+ steps / drafts)
#    --cuda-graph is left off for the first correctness run; turn it on (auto/required)
#    for performance, and read the CUDA Graph line in stderr to confirm it did not fall
#    back to eager (see the rsinfer skill).
set -x
SPEC_ARGS=()
if [ "${SPEC:-0}" = "1" ]; then
  SPEC_ARGS=(--speculative-algorithm eagle --speculative-num-steps 3 --speculative-num-draft-tokens 4)
fi

exec "$A" serve "$MODEL_DIR" \
  --workspace "$WS" \
  --served-model-name "$SERVED_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --gpus "$GPUS" \
  --max-context 32768 \
  --mem-fraction 0.85 \
  --cuda-graph auto \
  "${SPEC_ARGS[@]}"
