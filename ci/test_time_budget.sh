#!/usr/bin/env bash
# Exercise the workflow's time budget without waiting for its deadlines.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
mkdir "$work/bin"
awk '
  /^      - name: Reserve time for CI cleanup/ { step=1; next }
  step && /^        run: \|/ { body=1; next }
  body && /^      - name:/ { exit }
  body && /^          / { sub(/^          /, ""); print }
' "$here/../.forgejo/workflows/ci.yml" > "$work/budget.sh"
test -s "$work/budget.sh"
printf '#!/bin/sh\necho "$STUB_NOW"\n' > "$work/bin/date"
chmod +x "$work/bin/date"
check() {
  local elapsed=$1 want=$2
  PATH="$work/bin:$PATH" STUB_NOW=$elapsed CI_JOB_STARTED_EPOCH=0 \
    GITHUB_ENV="$work/env" "$BASH" "$work/budget.sh"
  grep -qx "CI_SUITE_TIMEOUT_MINUTES=$want" "$work/env"
  rm "$work/env"
}
check 0 170
check 1 169
check 600 160
check 5400 80
if PATH="$work/bin:$PATH" STUB_NOW=10200 CI_JOB_STARTED_EPOCH=0 \
    GITHUB_ENV="$work/env" "$BASH" "$work/budget.sh"; then
  echo 'An exhausted time budget must fail before starting a container' >&2
  exit 1
fi
echo 'CI time budget: all checks passed'
