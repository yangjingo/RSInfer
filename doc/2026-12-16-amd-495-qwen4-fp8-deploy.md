# 在 AMD 495 上手动部署 RSInfer 与 Qwen4 FP8

2026-12-16 · 2026-12-28 更新分支名 · 使用 [yangjingo/RSInfer 的 AMD 分支](https://github.com/yangjingo/RSInfer/tree/feat/amd-gfx1151-qwen4-fp8) · 原部署验证版本 `9a0d4fa`

在 **AMD 495 宿主机的 Bash** 中执行下列命令。首次部署需要 Git、Docker、Python 3、curl，登录账号需要能运行 Docker、访问 GitHub，并能读取机器上的官方 FP8 权重。服务提供 OpenAI 兼容接口，地址为 `http://127.0.0.1:18156/v1`，模型名为 `Qwen4-35B-A3B-FP8`。

## 先看这台机器上有没有已部署的服务

```bash
docker ps -a --filter 'name=^/rsinfer-495-manual$' --format '{{.Names}}  {{.Status}}  {{.Ports}}'
```

| 看到的状态 | 下一步 |
| --- | --- |
| `Up` | 直接去第 3 步核对这次启动，再用第 4 步发请求 |
| `Exited (0)` | 执行 `docker start rsinfer-495-manual`，再做第 3、4 步 |
| 其他退出码 | 执行 `docker logs --tail 80 rsinfer-495-manual`，按文末故障表处理 |
| 没有输出 | 从第 1 步开始。若已按本指南克隆好两个仓库，从第 2 步开始 |

接手已有容器时，用下方命令确认三个实际挂载路径。`/src` 对应宿主机的 AMD 分支检出，`/registry` 对应通用包，`/model` 对应权重。后续更新需在这个检出目录进行。

```bash
docker inspect rsinfer-495-manual --format '{{range .Mounts}}{{println .Destination .Source}}{{end}}'
```

## 1. 从 GitHub 拉取代码和通用包

首次部署使用独立目录 `$HOME/rsinfer-amd-495`。第一个仓库提供 RSInfer、Qwen4 模型和 ROCm 算子，第二个仓库提供层、状态池和调度策略等通用依赖。固定通用包版本可以在全新检出上复现工作区。

```bash
(
  set -e
  mkdir -p "$HOME/rsinfer-amd-495"
  cd "$HOME/rsinfer-amd-495"
  git clone --single-branch --branch feat/amd-gfx1151-qwen4-fp8 https://github.com/yangjingo/RSInfer.git RSInfer
  git clone https://github.com/open-agent-infra/rsinfer-packages.git rsinfer-packages
  git -C rsinfer-packages checkout --detach 71a35abd8eebbad4bac7c87556046989c4d6a3f6
  git -C RSInfer log -1 --format='%H %s'
)
```

## 2. 用本机镜像装包并启动

先确认 GPU 可用、`ss` 输出中没有占用 18156 的监听项。模型目录默认为 `$HOME/models/Qwen4-35B-A3B-FP8`。如果使用其他登录账号，先用 `export QWEN4_FP8_DIR=/实际的权重目录` 指向已有模型的绝对路径。保留其中的 `tokenizer-compat/`，以便加载快速分词器和对话模板。

```bash
docker ps --format '{{.Names}}  {{.Status}}  {{.Ports}}'
ss -lnt 'sport = :18156'
ls -l /dev/kfd /dev/dri/renderD128
```

整段执行下方命令。Docker 使用本机缓存的 `strix-vllm:0.3.4`，覆盖镜像的默认入口，先离线装配 10 个包，再启动 RSInfer。源码、通用包和权重均只读挂载。工作区 `/work/ws` 和运行目录 `/work/run` 位于这个新容器内。命令输出容器 ID 后，继续第 3 步确认启动结果。

```bash
(
  set -e
  cd "$HOME/rsinfer-amd-495"
  IMAGE='ghcr.io/asf0/strix-vllm:0.3.4@sha256:a41ab508ebe960f6c542b29c2cfab0f685711a6c3b6e3fff64b2901b61cec3cb'
  WEIGHTS="${QWEN4_FP8_DIR:-$HOME/models/Qwen4-35B-A3B-FP8}"
  NAME=rsinfer-495-manual
  PORT=18156

  docker image inspect "$IMAGE" --format '{{.Id}}'
  python3 - "$WEIGHTS" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
shards = set(json.loads((root / "model.safetensors.index.json").read_text())["weight_map"].values())
required = {"config.json", "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/chat_template.jinja"}
missing = sorted(name for name in shards | required if not (root / name).is_file())
if len(shards) != 33 or missing:
    raise SystemExit(f"Expected 33 shards, found {len(shards)} in the index. Missing files: {missing}")
print("Found all 33 shards and tokenizer files.")
PY

  docker run -d --pull=never --name "$NAME" \
    --device /dev/kfd --device /dev/dri --ipc=host --security-opt label=disable \
    -e OMP_NUM_THREADS=2 -p "127.0.0.1:$PORT:18156" \
    --mount "type=bind,src=$PWD/RSInfer,dst=/src,readonly" \
    --mount "type=bind,src=$PWD/rsinfer-packages/packages,dst=/registry,readonly" \
    --mount "type=bind,src=$WEIGHTS,dst=/model,readonly" \
    -w /src --entrypoint bash "$IMAGE" -ec '
      python deploy/rsinfer.py pkg install \
        ./deploy/packages/qwen4 ./deploy/packages/kernels-qwen4 ./deploy/packages/kernels-qwen4-rocm \
        --workspace /work/ws --mode copy --offline --registry /registry \
        --device cuda --arch gfx1151 --with-runtime strix --with-runtime triton

      exec python deploy/rsinfer.py serve /model \
        --workspace /work/ws --run /work/run --device cuda --host 0.0.0.0 --port 18156 \
        --max-context 33792 --max-rows 16 --max-slots 88 --token-budget 2048 \
        --kv-dtype fp8 --mem-fraction 0.70 --set state.kv.pages=14572 --overlap \
        --set model.qwen4_ple_host=true --set model.qwen4_prefill_kmajor=true \
        --set model.qwen4_dense_w8_bytes=3221225472 --set model.qwen4_decode_hc_w8=true \
        --speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-num-draft-tokens 3 \
        --cuda-graph required --graph-buckets 1 2 4 8 16 --graph-memory-bytes 2147483648 \
        --set "frontend.chat_template_kwargs={\"enable_thinking\":false}"
    '
)
```

本次使用 AMD 495 的 `gfx1151` 算子、32K 输入、33,792 总上下文、最多 16 个并发请求、FP8 KV、主机 PLE 和 MTP=2。小批量解码开启跨层 HC，给运行时 W8 投影副本预留最多 3 GiB。ROCm 使用 PyTorch 的 `cuda` 设备接口。对话模板设置了 `enable_thinking=false`，方便直接检查回答。

## 3. 确认引擎和计算图就绪

以下命令只跟踪容器本次启动的日志。实机全新启动约 88 秒。等看到 `CUDA Graph: captured 5 bucket(s) [1..16] (verify+draft, ...)` 和 `Engine ready! Serving Qwen4-35B-A3B-FP8` 后按 **Ctrl+C** 退出日志跟踪，服务继续在后台运行。HTTP 健康检查可能在权重和图准备完成前就返回成功。

```bash
docker logs --since "$(docker inspect -f '{{.State.StartedAt}}' rsinfer-495-manual)" -f rsinfer-495-manual
```

每次启动或重启后都运行下方检查。命令读取 worker 的最后一条计划，核对五档计算图、空的回退原因，以及 MTP 的 verify、draft 和 greedy verify。通过时输出图信息并正常退出。

```bash
docker exec -i rsinfer-495-manual python - <<'PY'
import json
from pathlib import Path

log = next(Path("/work/run/host-a/snapshots/.run").glob("worker-*/log"))
plans = [line for line in log.read_text().splitlines() if line.startswith("core.plan: ")]
if not plans:
    raise SystemExit("Waiting for the worker plan. Check docker logs for Engine ready! and retry.")
graph = json.loads(plans[-1].removeprefix("core.plan: "))["cuda_graph"]
print(graph)
assert graph["mode"] == "required" and graph["buckets"] == [1, 2, 4, 8, 16]
assert not graph["reason"] and graph["verify"] and graph["draft"] and graph["greedy_verify"]
PY
```

## 4. 在宿主机发真实请求

```bash
curl -fsS http://127.0.0.1:18156/health
curl -fsS http://127.0.0.1:18156/v1/models
curl -fsS --max-time 120 http://127.0.0.1:18156/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"中国的首都是哪里？只回复城市名。"}],"temperature":0,"max_tokens":32}'
```

健康状态应为 `ok`，模型列表应含 `Qwen4-35B-A3B-FP8`，对话响应的 `choices[0].message.content` 应有正文。本机示例返回了“北京”。下面的流式请求会输出多个 `data:` 事件，最后一项为 `data: [DONE]`。

```bash
curl -fsSN --max-time 120 http://127.0.0.1:18156/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","prompt":"The capital of France is","temperature":0,"max_tokens":8,"stream":true}'
```

端口只绑定在 AMD 主机的回环地址。如果从自己的电脑访问，在**自己的电脑**上将下面的 SSH 目标替换成实际登录账号和主机，保持隧道开启。另开终端即可沿用本节的请求地址。

```bash
ssh -N -L 127.0.0.1:18156:127.0.0.1:18156 用户名@AMD主机
```

## 5. 停机、重启和更新代码

| 操作 | 宿主机命令 |
| --- | --- |
| 查看状态 | `docker exec rsinfer-495-manual python deploy/rsinfer.py status --run /work/run` |
| 保存容器日志 | `docker logs rsinfer-495-manual > rsinfer-495.log 2>&1` |
| 停止并释放 GPU | `docker stop --timeout 60 rsinfer-495-manual` |
| 重新启动已停止的容器 | `docker start rsinfer-495-manual`，然后重复第 3、4 步 |

**旧部署只需迁移一次。** 如果本地还在原 AMD 功能或性能分支上，先运行下列命令。它会检查新分支包含当前提交，并更新本地分支名和跟踪关系。用 `--single-branch` 克隆的目录还需要更新抓取规则。此步骤不切换代码版本，也不重启服务。新部署可直接跳过。

```bash
(
  set -e
  cd "$HOME/rsinfer-amd-495/RSInfer"
  current=$(git branch --show-current)
  case "$current" in
    feat/amd-mx495-qwen4-fp8|perf/amd-mx495-qwen4-fp8) ;;
    *) exit 1 ;;
  esac
  test -z "$(git status --porcelain)"
  branch=feat/amd-gfx1151-qwen4-fp8
  test -z "$(git branch --list "$branch")"
  git fetch origin "refs/heads/$branch:refs/remotes/origin/$branch"
  git merge-base --is-ancestor HEAD "origin/$branch"
  if [ "$(git config --get-all remote.origin.fetch)" = "+refs/heads/$current:refs/remotes/origin/$current" ]; then
    git remote set-branches origin "$branch"
  fi
  git branch -m "$branch"
  git branch --set-upstream-to="origin/$branch"
)
```

更新代码时，使用最初部署的账号，从宿主机运行下列命令。先拉取远端分支，确认可以快进后再停机更新。容器每次启动都会从挂载的代码重新装包。保留宿主机上的两个仓库和模型目录，随后按第 3、4 步重新验收。

```bash
(
  set -e
  cd "$HOME/rsinfer-amd-495/RSInfer"
  branch=feat/amd-gfx1151-qwen4-fp8
  test "$(git branch --show-current)" = "$branch"
  test -z "$(git status --porcelain)"
  git fetch origin "$branch"
  git merge-base --is-ancestor HEAD FETCH_HEAD
  docker stop --timeout 60 rsinfer-495-manual
  git merge --ff-only FETCH_HEAD
  git log -1 --format='%H %s'
  docker start rsinfer-495-manual
)
```

## 常见问题

| 现象 | 处理 |
| --- | --- |
| Docker 找不到固定镜像 | 在 AMD 宿主机上用 `docker image ls --digests ghcr.io/asf0/strix-vllm` 核对缓存。若缓存已清理，使用第 2 步的完整 `IMAGE` 值执行 `docker pull` 后重试。 |
| 找不到权重、分词器或 `/registry` | 确认 `QWEN4_FP8_DIR` 指向含权重索引的目录，通用包目录为 `$HOME/rsinfer-amd-495/rsinfer-packages/packages`。 |
| 同名容器已存在或端口已占用 | 先查开头的容器状态和第 2 步的端口列表，确认现有实例的用途。需要另用端口时修改第 2 步的宿主机 `PORT` 以及后续请求和隧道地址。 |
| 启动退出、GPU 内存不足或录图失败 | 先查 `docker logs --tail 80 rsinfer-495-manual` 和 `docker ps`。待其他 GPU 任务释放资源后再启动，保留 `--cuda-graph required`。 |
| 要改变挂载或启动参数 | 已创建的容器会复用原参数。保存日志并停止本实例后，用 `docker rename rsinfer-495-manual rsinfer-495-previous` 保留旧实例，再执行第 2 至 4 步。 |

更多配置和压测口径见 [AMD 495 完整实测记录](evaluations/qwen4-fp8-gfx1151.md)。
