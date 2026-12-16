# RSInfer on 4x RTX 5090 — container environment

在 4×RTX 5090 上用 RSInfer 起引擎的容器环境。基础镜像沿用 vLLM 的
`vllm/vllm-openai:v0.34.0`（Qwen 基线的镜像），保证运行库版本和 vLLM 基线一致。

> 本目录只负责**环境与启动脚本**。它在功能上验证的是 **Qwen3.8**（`qwen38` 包）。
> **Qwen4 尚未在 RSInfer 中实现**——仓库里只有 config 解析与 CPU 参照算子
> （`deploy/packages/qwen4`、`deploy/packages/kernels-qwen4`），没有 `package.toml` /
> `recipe.py` / `model@1`，`pkg install qwen4` 会失败。等 Qwen4 移植完成后再回到这里。

## 文件

| 文件 | 作用 |
|---|---|
| `Dockerfile` | `FROM vllm/vllm-openai:v0.34.0`，拷入仓库，只补装 pyright/pytest 等测试工具 |
| `docker-compose.yml` | 桥接网络 + `8088:8088` 端口映射、`ipc: host`、挂载 `/mnt2` 与仓库、GPU 4–7、工作区命名卷 |
| `start_rsinfer_qwen38.sh` | 装包 + `rsinfer serve`（参数映射自 vLLM 脚本） |
| `smoke_test.sh` | `status` / `/health` / `chat` / `/v1/completions` 冒烟 |
| `proxy.env.example` | `pkg install` 需要的代理（复制为 `proxy.env`，不提交） |

## 快速开始

```sh
cd /mnt2/y00842095/RSInfer-NV

# 构建（若拉取基础镜像/装测试工具需要代理，先在宿主 export 代理）
docker compose -f deploy/docker/docker-compose.yml build

# 起容器（会先 pkg install，再 serve；前台日志）
docker compose -f deploy/docker/docker-compose.yml up

# 另开一个终端：冒烟
docker compose -f deploy/docker/docker-compose.yml exec rsinfer \
    bash deploy/docker/smoke_test.sh
```

## 基础镜像里已有的东西（无需再装）

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.12.3 | RSInfer 要求 ≥3.12 |
| torch | 2.14.0+cu130 | arch list 含 `sm_120`，**RTX 5090 可用** |
| triton | 3.8.0 | `kernels-triton` 需要 |
| flashinfer | 0.7.3 | `kernels-flashinfer` 需要 |
| transformers | 5.22.2 | 前端 / tokenizer |
| fastapi / uvicorn / jinja2 | ✓ | `frontend.http` 需要 |
| msgspec / pyzmq / safetensors | ✓ | 引擎核心与权重读取 |

**torch 版本**：`pyproject.toml` pin 的是 `torch==2.11.0`，与镜像的 2.14.0 不同。按
“RSInfer 与基线运行库版本一致”的原则，这里**保留镜像的 2.14.0**，不降级。因此必须在容器里
设 `RSINFER_PYTHON=/usr/bin/python3`（compose 已设），否则 `deploy/bin/rsinfer` 会走
`uv run`，进而按 pyproject 重新 sync、装成 torch 2.11。

## 参数映射（vLLM → RSInfer）

参照 `/mnt2/y00842095/vllm/start_vlm_qwen.sh`：

| vLLM | RSInfer | 说明 |
|---|---|---|
| `vllm serve <dir>` | `rsinfer serve <dir>` | 模型目录都是位置参数 |
| `--served-model-name` | `--served-model-name` | 同名 |
| `--host` / `--port` | `--host` / `--port` | 同名 |
| `--tensor-parallel-size 4` | *（无对应）* | RSInfer 用 `--gpus a,b,c` 每卡起一个 DP worker；qwen38 recipe 不做权重分片 |
| `--max-model-len 131072` | `--max-context 131072` | 脚本里先用 32768 便于验证 |
| `--speculative-config '{mtp...}'` | `--speculative-algorithm eagle`（+`--speculative-num-steps`/`-draft-tokens`） | 脚本里 `SPEC=1` 打开 |
| `--mem-fraction-static`（SGLang） | `--mem-fraction` | 默认 0.85 |
| `--kv-cache-dtype` | `--kv-dtype` | 视 KV store 是否支持 |

## 用哪个模型验证

功能验证用 **`Qwen/Qwen3.5-4B`**（8.8 GiB bf16）：与 Qwen3.8-27B 同族（`model_type:
qwen3_5`，32 层 vs 64 层），单张 32 GiB 5090 装得下，走的还是 GDN + full-attention 同一条
路径。`Qwen/Qwen3.8-27B` 是 52 GiB，单卡放不下，需要分片或量化 checkpoint，等 4B 跑通后再上。

脚本里改模型/端口：

```sh
MODEL_DIR=/mnt2/y00842095/huggface_models/Qwen/Qwen3.8-27B GPUS=0,1,2,3 PORT=8088 \
    bash deploy/docker/start_rsinfer_qwen38.sh
```

## GPU 与端口

- 0–3 号卡被在跑的 vLLM 容器（`nvidia-qwen`，30 GiB/张）占着；compose 里用
  `device_ids: ["4","5","6","7"]` 把**宿主 4–7** 给进来。
- **容器内 GPU 索引是本地索引 0–3**：docker 会把 `device_ids` 重映射，宿主 4 → 容器 0。
  所以 `--gpu` / `GPUS` 要传 **0..3**（单卡精度验证传 `0`），**不要传宿主索引 4–7**，否则
  worker 会以 `torch sees no CUDA device` 退出。启动脚本默认 `GPUS=0`。
- 宿主 8088 被在跑的 vLLM（host 网络）占着，所以映射成 **`8089:8088`**：宿主访问 8089，
  容器内引擎仍监听 8088（与 vLLM 脚本一致）。宿主上若 8089 也被占，改 compose 的左边。

## 代理

容器内 `pkg install` 需要访问 `open-agent-infra.github.io`。宿主 export 的是**大写**
`HTTP_PROXY`/`HTTPS_PROXY`，且**小写 `http_proxy`/`https_proxy` 是空值**——空值会覆盖大写，
让包管理器以为没有代理。所以本目录：

- 不把代理写进 compose 的 environment；
- 启动脚本先 `unset http_proxy https_proxy`，再 source `proxy.env`（若存在）。

```sh
cp deploy/docker/proxy.env.example deploy/docker/proxy.env
# 填好账号密码，chmod 600；该文件被 deploy/docker/.gitignore 忽略
```

## 已知限制

- **Qwen4 未实现**：`pkg install qwen4` 会失败，本环境的功能验证以 Qwen3.8 为准。
- 首次 `pkg install` 需要网络（或已有缓存 `RSINFER_PKG_CACHE`）。
- `--cuda-graph auto` 在超预算/不可捕获算子/桶不足时会**静默回退 eager**。看启动日志的
  `CUDA Graph:` 行确认；做性能验证时改 `required` 让它 fail-fast。
