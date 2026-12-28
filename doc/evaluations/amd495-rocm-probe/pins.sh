# Constants shared by the runner and the gated GitHub command.
BASE=96e74decdb603de9a6fb595290f4c46247418f84
FIX=4af03eb8c1b78dcaf6dc69903630365ef53ec76e
AMD=fb961da26ef6762ac9b8db31f1d524fdf266d60c
REG=71a35abd8eebbad4bac7c87556046989c4d6a3f6
IMAGE=ghcr.io/asf0/strix-vllm:0.3.4@sha256:a41ab508ebe960f6c542b29c2cfab0f685711a6c3b6e3fff64b2901b61cec3cb
UP=open-agent-infra/RSInfer
FORK=yangjingo/RSInfer
BRANCH=fix/pkg-rocm-gfx-probe

check_refs() {
  local repo=$1 actual
  git -C "$repo" fetch -q --no-tags "https://github.com/$UP.git" refs/heads/master
  test "$(git -C "$repo" rev-parse FETCH_HEAD)" = "$BASE" || { echo 'Upstream moved. Reassess the diff and rerun.' >&2; return 1; }
  git -C "$repo" fetch -q --no-tags "https://github.com/$FORK.git" "refs/heads/$BRANCH"
  test "$(git -C "$repo" rev-parse FETCH_HEAD)" = "$FIX" || { echo 'Candidate changed. Rerun on the new commit.' >&2; return 1; }
  test "$(git -C "$repo" rev-parse HEAD)" = "$FIX"
  test "$(git -C "$repo" show -s --format=%P HEAD)" = "$BASE"
  test -z "$(git -C "$repo" status --porcelain)"
  actual=$(git -C "$repo" diff --name-only --no-renames "$BASE...$FIX")
  test "$actual" = $'deploy/pkg/env.py\ntests/units/pkg/test_pkg_hardening.py'
  git -C "$repo" diff --check "$BASE...$FIX"
  git -C "$repo" diff --stat "$BASE...$FIX"
}
