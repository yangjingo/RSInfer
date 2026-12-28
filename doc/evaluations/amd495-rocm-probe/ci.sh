#!/usr/bin/env bash
# Can be retried after a host-side dependency or ZeroMQ problem. Requires complete GPU evidence.
set -Eeuo pipefail
umask 077
KIT=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$KIT/pins.sh"
OUT=$(cd -- "${1:?Pass the run directory}" && pwd -P)
(cd "$KIT" && sha256sum -c "$OUT/tools.sha256")
cmp "$OUT/pins" <(printf '%s\n' "$BASE" "$FIX" "$AMD" "$REG" "$IMAGE")
cd "$OUT/fix"
check_refs "$PWD"
python3 "$KIT/report.py" "$OUT" > "$OUT/gpu-check.log"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV UV_PROJECT_ENVIRONMENT PYTEST_ADDOPTS
export OMP_NUM_THREADS=1
uv sync --frozen --python 3.12 --extra cpu 2>&1 | tee "$OUT/sync.log"
uv run --no-sync pyright 2>&1 | tee "$OUT/pyright.log"
uv run --no-sync pytest -q tests/units/pkg 2>&1 | tee "$OUT/pkg.log"
scope=$(PYTHONPATH=engine uv run --no-sync python .github/scripts/framework_changed.py "$BASE")
test "$scope" = false
uv run --no-sync pytest -n 2 --ignore=tests/framework 2>&1 | tee "$OUT/pytest.log"
check_refs "$PWD"
# Publish aggregate counts only. Do not copy unfiltered logs into a public PR.
python3 - "$OUT" <<'PY'
import re,sys
from pathlib import Path
out=Path(sys.argv[1])
lines=["- Pyright passed with the CPU extra."]
for title, path in (("Package tests","pkg.log"),("Non-framework CI selection","pytest.log")):
    s=(out/path).read_text(errors="replace")
    counts=re.findall(r"\b(\d+) passed\b",s)
    if not counts or int(counts[-1]) < 31 or re.search(r"worker .*crashed|Fatal Python error|INTERNALERROR|[1-9]\d* (?:failed|errors?|skipped|xfailed)\b",s):
        sys.exit("BLOCKED: check " + path)
    lines.append(f"- {title} — {counts[-1]} passed.")
(out/"PR.md").write_text((out/"pr-base.md").read_text()+"\n"+"\n".join(lines)+"\n")
PY
cd "$OUT"
sha256sum pins tools.sha256 image-id weights.json host-cpu summary.json PR.md pyright.log pkg.log pytest.log \
  {A,B,C,D}/* > validation.sha256.tmp
mv validation.sha256.tmp validation.sha256
echo 'PASS — validation.sha256 and PR.md are ready. No PR has been sent.'
