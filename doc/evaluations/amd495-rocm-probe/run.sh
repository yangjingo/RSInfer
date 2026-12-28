#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
KIT=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$KIT/pins.sh"
: "${1:?Usage: bash run.sh /new/evidence/directory}"
mkdir -- "$1"
OUT=$(cd -- "$1" && pwd -P)
echo "Evidence: $OUT"
exec > >(tee "$OUT/run.log") 2>&1
trap 'echo "BLOCKED line $LINENO. Keep $OUT and do not open a PR." >&2' ERR
for name in git docker python3 uv sha256sum; do
  command -v "$name" >/dev/null || { echo "BLOCKED: missing $name"; exit 2; }
done
python3 -c 'import sys; sys.exit(sys.version_info < (3,11))'
test -c /dev/kfd && test -d /dev/dri || { echo "BLOCKED: /dev/kfd or /dev/dri missing"; exit 2; }
ls -l /dev/kfd /dev/dri/renderD*
docker ps --format '{{.Names}} {{.Status}} {{.Ports}}'
if [[ -n "$(docker ps -q --filter 'name=^/rsinfer-495-manual$')" ]]; then
  echo 'BLOCKED: manual service uses the test device. Wait for an idle window.'
  exit 2
fi
WEIGHTS=$(realpath -e "${QWEN4_FP8_DIR:-$HOME/models/Qwen4-35B-A3B-FP8}")
docker image inspect "$IMAGE" --format '{{.Id}}' > "$OUT/image-id"
printf '%s\n' "$BASE" "$FIX" "$AMD" "$REG" "$IMAGE" > "$OUT/pins"
grep -m1 'model name' /proc/cpuinfo > "$OUT/host-cpu"
grep -Eq '(^|[^0-9])495([^0-9]|$)' "$OUT/host-cpu" || { echo 'BLOCKED: confirm that the host is the AMD 495'; exit 2; }
python3 - "$WEIGHTS" > "$OUT/weights.json" <<'PY'
from pathlib import Path
import hashlib,json,sys
p = Path(sys.argv[1])
shards = set(json.loads((p/"model.safetensors.index.json").read_text())["weight_map"].values())
small = {"config.json","model.safetensors.index.json","tokenizer-compat/tokenizer.json",
         "tokenizer-compat/tokenizer_config.json","tokenizer-compat/chat_template.jinja"}
missing = [s for s in shards | small if not (p/s).is_file() or not (p/s).stat().st_size]
if missing or len(shards) != 33:
    raise SystemExit(f"Expected 33 shards. Observed {len(shards)}. Missing/empty: {missing}")
print(json.dumps(dict(shards={s:(p/s).stat().st_size for s in sorted(shards)},
    sha256={s:hashlib.sha256((p/s).read_bytes()).hexdigest() for s in sorted(small)}), indent=2))
PY
git clone -q --no-checkout "https://github.com/$FORK.git" "$OUT/fix"
git -C "$OUT/fix" checkout -q --detach "$FIX"
check_refs "$OUT/fix"
git -C "$OUT/fix" worktree add -q --detach "$OUT/base" "$BASE"
git -C "$OUT/fix" worktree add -q --detach "$OUT/amd" "$AMD"
git clone -q --no-checkout https://github.com/open-agent-infra/rsinfer-packages.git "$OUT/registry"
git -C "$OUT/registry" checkout -q --detach "$REG"
cmp "$OUT/base/deploy/pkg/env.py" "$OUT/amd/deploy/pkg/env.py"
cmp "$OUT/base/deploy/pkg/cli.py" "$OUT/amd/deploy/pkg/cli.py"
(cd "$KIT" && sha256sum *.py *.sh) > "$OUT/tools.sha256"
cid=''
cleanup_arm() {
  if [[ -n "$cid" ]]; then
    docker rm -f "$cid" >/dev/null || echo "Remove only test container $cid after checking logs." >&2
    cid=''
  fi
}
trap cleanup_arm EXIT
trap 'exit 130' INT TERM
for arm in B A C D; do
  name="rsinfer495-${arm,,}-$$"
  echo "=== $arm / $name ==="
  core="$OUT/base"
  overlay=()
  if [[ $arm == C || $arm == D ]]; then
    core="$OUT/fix"
    overlay=(--mount "type=bind,src=$core/deploy/pkg/env.py,dst=/src/deploy/pkg/env.py,readonly")
  fi
  mkdir "$OUT/$arm"
  cid=$(docker create --pull=never --name "$name" \
    --device /dev/kfd --device /dev/dri --ipc=host --security-opt label=disable \
    -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    --mount "type=bind,src=$core,dst=/core,readonly" \
    --mount "type=bind,src=$OUT/amd,dst=/src,readonly" "${overlay[@]}" \
    --mount "type=bind,src=$OUT/registry/packages,dst=/registry,readonly" \
    --mount "type=bind,src=$WEIGHTS,dst=/model,readonly" \
    --mount "type=bind,src=$KIT,dst=/kit,readonly" \
    -w /src --entrypoint python "$IMAGE" /kit/case.py "$arm")
  printf '%s\n' "$cid" > "$OUT/$arm/container-id"
  rc=0
  docker start --attach "$cid" || rc=$?
  docker logs "$cid" > "$OUT/$arm/docker.log" 2>&1
  docker inspect --format '{{.State.ExitCode}}' "$cid" > "$OUT/$arm/exit"
  docker cp "$cid:/work/evidence/." "$OUT/$arm/"
  cleanup_arm
  test "$rc" -eq 0
  test "$(cat "$OUT/$arm/exit")" = 0
  test -s "$OUT/$arm/result.json"
done
python3 "$KIT/report.py" "$OUT"
bash "$KIT/ci.sh" "$OUT"
echo 'Verification finished. Inspect summary.json and PR.md before the separate submission step.'
