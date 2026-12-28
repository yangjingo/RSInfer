# RSInfer｜AMD 495 真机验证与上游 PR 手册

**历史验证手册 · 2026-12-28 · [上游 PR #27](https://github.com/open-agent-infra/RSInfer/pull/27) 已合入。**

原候选分支已经删除。下文保留当时的流程，`run.sh`、`ci.sh` 和 `submit.sh` 会检查原始分支和提交，现已无法按原样运行。需要复核解析器时，可按第 1 节获取脚本，再使用文末附录的固定提交。无需重新发 PR。

目标是在同一台 Ryzen AI Max+ PRO 495 / Radeon 8065S 上，证明候选修复让原部署命令删掉 `--arch gfx1151` 后，自动选包、实际装包、请求期算子调用和输出仍与显式基线一致。**四组验收、CPU 回归和提交范围全部通过，再开一个上游 PR。任何一项缺证据，都先保留日志。**

## 1. 直接执行

在 AMD 495 宿主机上使用有 Docker 权限的 Linux 账号，准备 Bash、Git、Python ≥ 3.11、uv、sha256sum 和本地官方 FP8 权重。发 PR 时需要已登录 `yangjingo` 的 gh。

**从个人 AMD 分支获取手册和脚本。** 推荐在临时目录单独检出，避免影响已部署的服务。若已有干净的最新 AMD 分支检出，可直接在其仓库根目录从设置 `KIT` 开始。脚本另行检出实验所需的完整仓库和固定提交，输出保存在仓库外。

先查机器是否空闲。有其他 GPU 作业时等空闲窗口，保留现有 `rsinfer-495-manual` 的状态和挂载。不要停止他人任务、重用生产工作区或覆盖现有容器。

```bash
set -euo pipefail
CHECKOUT=$(mktemp -d "$HOME/rsinfer495-kit.XXXXXXXX")
git clone --depth 1 --single-branch --branch feat/amd-gfx1151-qwen4-fp8 \
  https://github.com/yangjingo/RSInfer.git "$CHECKOUT"
cd "$CHECKOUT"
KIT="$(git rev-parse --show-toplevel)/doc/evaluations/amd495-rocm-probe"
cd "$KIT"
sha256sum -c SHA256SUMS
source ./pins.sh
export QWEN4_FP8_DIR="${QWEN4_FP8_DIR:-$HOME/models/Qwen4-35B-A3B-FP8}"
docker ps --format '{{.Names}} {{.Status}} {{.Ports}}'
ls -l /dev/kfd /dev/dri/renderD*
if command -v amd-smi >/dev/null; then amd-smi process; fi
docker image inspect "$IMAGE" --format '{{.Id}}' || docker pull "$IMAGE"
printf 'KIT=%s\n' "$KIT"
```

如果模型不在默认路径，先将 `QWEN4_FP8_DIR` 指向实际目录。检查设备空闲后，在同一 Bash 会话中执行。`OUT` 必须是尚不存在的路径，放在 Git 仓库外。

```bash
OUT="$HOME/rsinfer495-$(date +%Y%m%d-%H%M%S)-$$"
printf 'OUT=%s\n' "$OUT"
bash "$KIT/run.sh" "$OUT"
cat "$OUT/summary.json"
cat "$OUT/PR.md"
(cd "$OUT" && sha256sum --quiet -c validation.sha256)
```

`run.sh` 只做验证。正常结束会输出 `PASS` 并生成 `validation.sha256`。**Agent 读完第 5 节、确认数据与 PR 正文一致后，继续执行第 6 节。** 任意非零退出先转第 7 节。切换终端后，用打印的绝对路径恢复 `KIT` 和 `OUT`。

## 2. 固定版本与实验边界

| 对象 | 固定版本 | 在本轮的作用 |
|---|---|---|
| [上游 master](https://github.com/open-agent-infra/RSInfer/commit/96e74decdb603de9a6fb595290f4c46247418f84) | `96e74de` | 旧探测器与 PR 基线。不要使用个人 fork 的 master |
| [候选修复](https://github.com/yangjingo/RSInfer/commit/4af03eb8c1b78dcaf6dc69903630365ef53ec76e) | `4af03eb` | `yangjingo:fix/pkg-rocm-gfx-probe`，1 个提交、2 个文件，+60 / −5 |
| [AMD 部署分支](https://github.com/yangjingo/RSInfer/tree/fb961da26ef6762ac9b8db31f1d524fdf266d60c) | `fb961da` | 保留已验证的 Qwen4、ROCm 算子和同一套部署引擎 |
| [公共包源](https://github.com/open-agent-infra/rsinfer-packages/tree/71a35abd8eebbad4bac7c87556046989c4d6a3f6) | `71a35ab` | 所有组用相同快照，离线装包 |
| [部署镜像与参数](https://github.com/yangjingo/RSInfer/blob/fb961da/doc/2026-12-16-amd-495-qwen4-fp8-deploy.md) | `ghcr.io/asf0/strix-vllm:0.3.4@sha256:a41ab508ebe960f6c542b29c2cfab0f685711a6c3b6e3fff64b2901b61cec3cb` | 用镜像内的 Python、HIP、torch、Triton 与 libstrix |
| [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | `4d35041f…` | 33 个分片及 `tokenizer-compat/`，全程同目录只读挂载 |

`pins.sh` 保存完整 SHA。获取工具用的 AMD 分支可以包含这份手册，运行实验仍固定在加入手册前的 `fb961da`。不要把本目录合入或复制到 `fix/pkg-rocm-gfx-probe`。

脚本记录 33 个分片的字节数与配置、索引、分词器和模板的 SHA-256。若本机有历史 `checkpoint.sha256`，可在权重目录额外运行 `sha256sum -c "$CHECKPOINT_MANIFEST"` 核对全部分片。没有做全分片哈希比对时，报告里只写“同一挂载与元数据已核对”。

**为什么要分两次装包？** 上游 Core 并不携带 AMD 的 Qwen4 包，且其引擎版本与部署分支有差异。脚本在每个新容器里分别执行以下两次安装。

- `/core` 为原始上游或候选提交，读取 `/src/deploy/packages` 的三份真实清单，验证要提交的代码。装入 `/work/ws-core`。
- `/src` 固定为 AMD 分支。A、B 保留原文件，C、D 只将候选的 `deploy/pkg/env.py` 只读挂到同名文件，装入 `/work/ws-deploy` 并从这里起服务。基线的探测器和 CLI 先与 AMD 版逐字比较。记录两边的探测器哈希和装包指纹。

每组新建容器、锁文件和运行目录，顺序为 **B → A → C → D**，同一时刻只运行一个服务。宿主机不映射端口。容器使用 `/dev/kfd`、`/dev/dri` 和 `--ipc=host`，挂载只读，不占用旧实例的工作区。每组退出后复制证据，清理本次创建的容器。结果目录保留工作树与日志。

## 3. 先按表判定，再看细节

以下为**预期结果**。`smXY` 由实机返回的 `(major, minor)` 拼成。只有读到 `(11,5)` 才写 `sm115`。A 中原始探测值和显式目标不同，完全符合旧逻辑。

| 组 | Core | 主装包命令 | 裸探测 → 有效目标 | 只请求 qwen4 | 显式要求三包 | 服务 |
|---|---|---|---|---|---|---|
| A · 旧显式 | 旧 | 有 `--arch gfx1151` | `smXY → gfx1151` | 10，含 ROCm | 两处均成功 | 正常运行，建立对照 |
| B · 旧自动 | 旧 | 无 `--arch` | `smXY → smXY` | 9，明确跳过 ROCm | 两处均因架构返回 1 | 无合法三包装配，记录 N/A |
| C · 新自动 | 修复 | 无 `--arch` | `gfx1151 → gfx1151` | 10，自动带入 ROCm | 两处均成功 | 与 A、D 一致 |
| D · 新显式 | 修复 | 有 `--arch gfx1151` | `gfx1151 → gfx1151` | 10，含 ROCm | 两处均成功 | 与 A、C 一致 |

**最关键的对比是 A ↔ C 和 D ↔ C。** A ↔ C 检查能否替代历史部署，D ↔ C 在同一修复版本上只删除架构参数。B ↔ C 定位旧缺陷。A ↔ D 验证显式使用者无回归。若 B 的错误来自缺权重、无设备、缺运行库或未知包，不能算复现。若 B 意外成功，先解释环境差异。

### 3.1 自动探测与推荐包

每一组先在容器内直接调用 `probe_environment(extra_runtimes_to_probe=("strix","triton"))`，不提供任何设备、架构和运行库覆盖。检查 `torch.version.hip` 非空、单卡可见、`gcnArchName` 去特性后缀为 `gfx1151`、`import strix, triton` 成功、`strix._C` 与 `torch.ops.strix.moe_fp8_run` 存在。记录 Python、torch、HIP、Triton、设备名、CU 和原始 capability。

修复后裸探测须为 `device=cuda`、`arch=gfx1151`、`cuda_version=""`。保留 `--device cuda` 是为了使用 PyTorch 的 HIP 接口。禁止设置 `HSA_OVERRIDE_GFX_VERSION` 或在容器里用 `uv --extra gpu` 替换 ROCm 环境。

下面是 `case.py` 的等价关键命令，供定位单项失败。**标准验收从第 1 节运行即可**。以下示例在同样挂载的独立诊断容器内使用，每次用空工作区。A/D 将 `arch` 改为 `arch=(--arch gfx1151)`；B/C 保持空数组。

```bash
cd /core
arch=()
P=(/src/deploy/packages/qwen4 /src/deploy/packages/kernels-qwen4 /src/deploy/packages/kernels-qwen4-rocm)
R=(--offline --registry /registry --json)
O=(--device cuda "${arch[@]}" --with-runtime strix --with-runtime triton)
python /kit/case.py probe
python deploy/rsinfer.py pkg resolve qwen4 --registry /src/deploy/packages "${arch[@]}" "${R[@]}"
python deploy/rsinfer.py pkg resolve "${P[@]}" "${O[@]}" "${R[@]}"
# B 的上条命令预期返回 1。自动脚本会继续检查两次实际安装的返回码和错误原因。
python deploy/rsinfer.py pkg install "${P[@]}" -w /work/ws-core --mode copy "${O[@]}" "${R[@]}"
cd /src
python deploy/rsinfer.py pkg install "${P[@]}" -w /work/ws-deploy --mode copy "${O[@]}" "${R[@]}"
```

`--with-runtime` 只是沿用原配方的可用性声明。**C 必须再做一次零覆盖安装**，不指定 `--device`、`--arch`、`--with-runtime`，也不点名 ROCm 包。

```bash
cd /core
python deploy/rsinfer.py pkg install qwen4 --registry /src/deploy/packages \
  --registry /registry --offline --mode copy -w /work/recommended --json
```

只看 `ok=true` 会漏掉 B 的静默跳过。核对 `packages[].name`、`skipped_recommends[].reasons`、`near_matches[].reasons` 和 `errors`。成功时 `verify.gates` 里的 `gate0.layout`、`gate1.check_tree` 必须通过。锁文件 `rsinfer.lock.toml` 中应包含 `kernels-qwen4-rocm`，对应单元 `kernels.qwen4_rocm`，且安装树里的 `unit.py` 哈希匹配。按每个包的名称、版本、units、digest 比较，忽略绝对路径及 requested 差异。

### 3.2 旧锁与覆盖优先级

在 C 的独立 `/work/stale` 中构造实机旧目标。沿用上一段 `P`、`R` 数组，仅该诊断步骤允许故意传错误架构。

```bash
cd /core
OLD=$(python -c 'import torch; print("sm%d%d" % torch.cuda.get_device_capability(0))')
python deploy/rsinfer.py pkg init -w /work/stale --mode copy --device cuda --arch "$OLD" \
  --with-runtime strix --with-runtime triton "${R[@]}"
python deploy/rsinfer.py pkg resolve "${P[@]}" -w /work/stale "${R[@]}"                         # 1，继承旧目标
python deploy/rsinfer.py pkg resolve "${P[@]}" -w /work/stale --reprobe "${R[@]}"               # 0，原锁不变
python deploy/rsinfer.py pkg resolve "${P[@]}" -w /work/stale --reprobe --arch gfx90a "${R[@]}" # 1，显式值优先
python deploy/rsinfer.py pkg install "${P[@]}" -w /work/stale --reprobe --mode copy "${R[@]}"   # 0，写入新锁
```

诊断时逐条运行有预期失败的命令。脚本对退出码 1 还会校验架构错误原文。不要手改旧锁、删除生产锁，或给主对照组补 `--reprobe`。

## 4. 验证实际算子命中

| 证据 | 必须观察到的结果 | 能证明的范围 |
|---|---|---|
| `hc.json` | 真实工作区的 catalog 自动选择 `rocm.qwen4.hc_norm@1`，`fallback=false`，实际调用集合仅该 solution | 非空 BF16 张量在 GPU 上执行，和参考实现对拍 |
| `plan.json` | 本次 TP1 worker 最后一条 `core.plan:` 的 prefill、decode、graph 三张完整表在 A/C/D 一致 | 启动时确定的实现和图能力 |
| `worker-*.log`、`windows.json`、`hits.json` | 两个请求窗口内关键函数返回非空设备张量，且验证图回放成功 | 模型请求实际经过对应 ROCm 实现和图回放路径 |
| `*.response.json` | HTTP 200，正文非空，两条各生成 16 token，以 `length` 结束。A/C/D 的文本、结束原因和 usage 相同 | 固定短、长输入的功能回归 |

**单算子对拍。** 在服务启动前执行 `cd /work && python /kit/case.py micro`。使用 `[8,4,2048]` BF16，种子 495，先仅注册参考包确认回退，再注册 ROCm，记录 `catalog.call`、同步 GPU 并检查有限值。数值遵循包内 `atol=rtol=0.02`，记录 `max_abs`。该算子会调用 `torch.ops.strix.grouped_gemma_rmsnorm_bf16`。

**冷启动。** A、C、D 全部使用以下参数。`serve-argv.json` 为实际命令。每组保持同一权重、TP1、FP8 KV、主机 PLE、W8 3 GiB、MTP=2。独立诊断若只复制这条命令将缺少请求观测脚本，不能据此放行。

```bash
cd /src
python deploy/rsinfer.py serve /model \
  --workspace /work/ws-deploy --run /work/run --device cuda --host 127.0.0.1 --port 18156 \
  --max-context 33792 --max-rows 16 --max-slots 88 --token-budget 2048 \
  --kv-dtype fp8 --mem-fraction 0.70 --set state.kv.pages=14572 --overlap \
  --set model.qwen4_ple_host=true --set model.qwen4_prefill_kmajor=true \
  --set model.qwen4_dense_w8_bytes=3221225472 --set model.qwen4_decode_hc_w8=true \
  --speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-num-draft-tokens 3 \
  --cuda-graph required --graph-buckets 1 2 4 8 16 --graph-memory-bytes 2147483648 \
  --set 'frontend.chat_template_kwargs={"enable_thinking":false}'
```

等 `Engine ready! Serving Qwen4-35B-A3B-FP8`，再查 `/health` 与 `/v1/models`。`cuda_graph.mode=required`，桶为 `[1,2,4,8,16]`，`reason` 为空，`verify/draft/greedy_verify` 全真。检查 `plan[phase]["layers.qwen4@1"]`，其中 `moe_fp8`、`gdn_output_gate`、`hc_norm`、`linear`、`paged_sparse_gqa`、`ple_lookup`、`paged_index_score`、`qsa_select`、`qsa_expand` 都要求 `rocm.qwen4.<名称>@1`。prefill 还要求 `rocm.qwen4.gdn_prefill@1`。当前 `ngram_hash` 与 `ple_gate` 走参考实现，保留两者的既有回退，禁止新增差异。

**真实请求。** 脚本串行 POST `/v1/completions`，温度 0、seed 495、`ignore_eos=true`、`max_tokens=16`。用不同前缀分别走短输入和长输入。长输入实际 `prompt_tokens` 须超过 2,048，以触发 QSA 索引评分。请求 JSON 随证据保存。

`watch.py` 仅在一次性容器中通过 Python 系统 site 的临时 `.pth` 加载，使用 `sys.monitoring.PY_RETURN`，不改 Git 和安装工作区。启动和录图期间不计数。每个请求单独按时间与标签过滤，以下每项需至少一次。

- `StrixMoe.forward`、`gdn_output_gate`、`hc_norm`、`paged_sparse_gqa`、`lookup_ple` 返回非空 GPU 张量。长输入额外要求 `paged_index_score`。
- `VerifyGraphPlan.run` 或 `run_dev` 在 `graph.replay()` 后成功返回。未成功准备而返回 `None` 的路径不计入。

这些记录证明指定 Python 实现被调用，图回放已返回。图内不会逐 token 重进 Python。`lookup_ple` 等实现还可能在内部选择不同分支。不要用计数推算 GPU kernel 数量、断言每个底层 kernel 都已验证，或据此宣称性能提升。若需 HIP 符号或耗时，另起独立 profiler 实验。

## 5. 核对证据与回归

在宿主机运行下面的摘要，按每一行核对 A/C/D。出现输出差异先保存原始响应和计划，再查种子、截断、模板、权重与运行时。不要通过放宽阈值让本轮通过。

```bash
python3 - "$OUT" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
for a in "ABCD":
    p=root/a
    get=lambda n: json.loads((p/(n+".json")).read_text())
    raw, rec = get("core-probe"), get("recommend")
    print(a, raw["gcnArchName"], raw["capability"], raw["arch"], rec["profile"], len(rec["packages"]))
    if a=="B":
        print(rec["skipped_recommends"],get("deploy")["errors"])
        continue
    print(get("hc"),get("plan")["cuda_graph"])
    for tag, counts in get("hits").items():
        print(tag,get(tag+".response")["usage"],counts)
PY
git -C "$OUT/fix" diff HEAD^ HEAD -- deploy/pkg/env.py tests/units/pkg/test_pkg_hardening.py
cat "$OUT/PR.md"
```

`ci.sh` 在独立候选检出下执行下列命令，容器中的 ROCm 环境不受影响。编制手册的环境曾在 ZeroMQ 本地绑定时失败，须在支持该操作的 495 宿主机完成普通 CI。脚本要求用例通过且无 worker 崩溃。

```bash
cd "$OUT/fix"
export OMP_NUM_THREADS=1
uv sync --frozen --python 3.12 --extra cpu
uv run --no-sync pyright
uv run --no-sync pytest -q tests/units/pkg
PYTHONPATH=engine uv run --no-sync python .github/scripts/framework_changed.py HEAD^  # false
uv run --no-sync pytest -n 2 --ignore=tests/framework
```

本候选未触发框架与 formal 范围。若另有代码提交，按仓库规范补跑 `uv run --no-sync pytest -n 8` 并作新版验收。不得将旧 SHA 的结果沿用到新提交。

## 6. 通过后向上游发 PR

**只有本地 Agent 确认第 3 至 5 节全部通过、PR 正文无本机路径或敏感内容时，才执行下方命令。** 提交器会重新计算验收结果，校验日志、脚本与正文校验和，检查远端提交和是否已有 PR。原候选分支已在远端，不需要额外 push。

```bash
bash "$KIT/submit.sh" "$OUT"
cat "$OUT/pr.url"
```

唯一允许的方向是 `yangjingo:fix/pkg-rocm-gfx-probe` → `open-agent-infra/RSInfer:master`。仅 `deploy/pkg/env.py`、`tests/units/pkg/test_pkg_hardening.py`。提交器用 `gh pr create`，标题为 `fix(pkg): detect ROCm gfx targets during environment probing`。不提交 AMD 分支、Qwen4 包、实验脚本或原始日志，不合并、不删分支。发现已有 PR 时返回已有链接，避免重复创建。

若远端 master、候选 SHA 或文件范围变化，先检查差异并重新固定版本。不要强推、自动 rebase 或绕过检查。网络中断时先用下方只读命令确认是否已创建。

```bash
gh api --method GET repos/open-agent-infra/RSInfer/pulls \
  -f state=all -f head=yangjingo:fix/pkg-rocm-gfx-probe --jq '.[].html_url'
```

## 7. 异常处理与回报

| 现象 | 下一步 |
|---|---|
| 容器无卡、未安装镜像、模型不齐或有在用服务 | 记录 BLOCKED，保留现有服务。查设备权限、镜像摘要及只读挂载。仅需诊断识别时可用附录 |
| B 误通过，或失败原因并非架构 | 查 `commands.jsonl`、两次 probe、`core.json` 和 `deploy.json`。确认容器与锁未复用，部署树挂载正确 |
| C 只有显式三包能成功 | 查 `recommend.json` 和 `recommended-install.json`。检查真实模块可发现性及 `--registry /src/deploy/packages` |
| 服务未就绪、OOM、图回退 | 查 `server.log`、`engine.log`、`worker-*.log` 与 GPU 占用。不改批次或显存参数单独救一组 |
| 有计划但无请求期记录 | 查 worker 日志中的 `AMD495_MONITOR` 和 `AMD495_EVENT`、系统 site 可写性、Python 版本及 `windows.json`。缺记录判 BLOCKED，不把预热当作请求 |
| 仅 CPU 测试被环境阻塞 | 排除 ZeroMQ、依赖和资源问题。原始 GPU 证据、代码与脚本均未变时，可执行 `bash "$KIT/ci.sh" "$OUT"` 重跑 CPU 与汇总 |
| 其他失败或脚本需修正 | 保存第一次失败证据，用新的 `OUT` 重跑全部对照。禁止手写通过标记或拼接不同轮次 |

本地 Agent 最终回报 **PASS / FAIL / BLOCKED**、A/B/C/D 实际探测及装包表、C 与 A/D 的差异、两条请求命中及回放证据、HC 误差、CPU 测试结果、证据目录、PR 链接或尚未提交的原因。B 的预期失败单独说明。

### 附录 · 不加载权重的快速定位

本目录的 `rsinfer_rocm_probe.py` 只检查解析器。若暂时缺少权重，可先运行下面的命令。此路径永远不生成 PR 放行凭据。

```bash
cd "$KIT"
source ./pins.sh
Q=$(mktemp -d "$HOME/rsinfer495-probe.XXXXXXXX")
git clone -q --no-checkout "https://github.com/$FORK.git" "$Q/fix"
git -C "$Q/fix" checkout -q --detach "$FIX"
git -C "$Q/fix" worktree add -q --detach "$Q/base" "$BASE"
git -C "$Q/fix" worktree add -q --detach "$Q/amd" "$AMD"
git clone -q --no-checkout https://github.com/open-agent-infra/rsinfer-packages.git "$Q/registry"
git -C "$Q/registry" checkout -q --detach "$REG"
for v in base fix; do
  rc=0
  docker run --rm --pull=never --device /dev/kfd --device /dev/dri \
    -v "$Q:/repos:ro" -v "$KIT:/kit:ro" --entrypoint python "$IMAGE" \
    /kit/rsinfer_rocm_probe.py --live --core "/repos/$v" --amd /repos/amd \
    --packages /repos/registry > "$Q/$v.json" || rc=$?
  echo "$v rc=$rc"
  cat "$Q/$v.json"
  if [[ $v == base ]]; then test "$rc" = 1; else test "$rc" = 0; fi
done
```

旧版 1 表示只有显式路径成功，新版 0 表示自动与显式都能选到 ROCm。2 表示环境或对照异常。没有 `--live` 的结果为模拟数据。

### 编制时已做的检查

在无 AMD 设备的环境中，候选的包管理测试 31 项通过，Pyright 0 错误、0 警告。使用模拟 HIP 属性和真实仓库清单跑过四组 CLI 对照，A、C、D 各 10 包，B 的推荐路径 9 包且强制安装返回 1。共 8 份成功装包锁的包指纹一致。使用合成事件检查过缺少 MoE、长输入评分、图回放时的拦截。该环境无法用 ZeroMQ 绑定本地 TCP，未完成普通 CI。上述记录不属于真机验收，不能据此开 PR。

### 源码依据

[探测与覆盖](https://github.com/yangjingo/RSInfer/blob/4af03eb/deploy/pkg/env.py#L190-L248) · [旧锁继承](https://github.com/yangjingo/RSInfer/blob/4af03eb/deploy/pkg/cli.py#L104-L155) · [Qwen4 推荐项](https://github.com/yangjingo/RSInfer/blob/fb961da/deploy/packages/qwen4/package.toml) · [ROCm 注册表](https://github.com/yangjingo/RSInfer/blob/fb961da/deploy/packages/kernels-qwen4-rocm/units/kernels/qwen4_rocm/unit.py) · [libstrix 调用](https://github.com/yangjingo/RSInfer/blob/fb961da/deploy/packages/kernels-qwen4-rocm/units/kernels/qwen4_rocm/ops.py) · [图回放](https://github.com/yangjingo/RSInfer/blob/fb961da/engine/core/plan/graph.py#L205-L269) · [仓库 CI](https://github.com/open-agent-infra/RSInfer/blob/96e74de/.github/workflows/ci.yml) · [PyTorch HIP](https://docs.pytorch.org/docs/2.16/notes/hip.html) · [Python 事件监测](https://docs.python.org/3.12/library/sys.monitoring.html)
