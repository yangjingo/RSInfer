#!/usr/bin/env bash
# Invoke only after local evidence and the generated public PR body have been reviewed.
set -Eeuo pipefail
umask 077
KIT=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$KIT/pins.sh"
OUT=$(cd -- "${1:?Pass the validated run directory}" && pwd -P)
if [[ -s "$OUT/pr.url" ]]; then cat "$OUT/pr.url"; exit 0; fi
cd "$OUT"
test -s validation.sha256 || { echo 'BLOCKED: no successful validation.'; exit 2; }
sha256sum --quiet -c validation.sha256
(cd "$KIT" && sha256sum --quiet -c "$OUT/tools.sha256")
cmp pins <(printf '%s\n' "$BASE" "$FIX" "$AMD" "$REG" "$IMAGE")
python3 "$KIT/report.py" "$OUT" > /dev/null
sha256sum --quiet -c validation.sha256
export GH_PROMPT_DISABLED=1 GH_HOST=github.com
gh auth status --hostname github.com
test "$(gh api user --jq .login)" = yangjingo
cd "$OUT/fix"
check_refs "$PWD"
existing=$(gh api --method GET "repos/$UP/pulls" -f state=all -f head="yangjingo:$BRANCH" --jq '.[].html_url')
if [[ -n "$existing" ]]; then
  printf 'Existing PR found. No new PR created.\n%s\n' "$existing"
  exit 3
fi
gh pr create --repo "$UP" --base master --head "yangjingo:$BRANCH" \
  --title "fix(pkg): detect ROCm gfx targets during environment probing" \
  --body-file "$OUT/PR.md" | tee "$OUT/pr.url"
