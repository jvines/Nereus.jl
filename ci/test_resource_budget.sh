#!/usr/bin/env bash
# Exercise the workflow's actual budget step without starting Docker jobs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
mkdir "$work/bin"
awk '
  /^      - name: Fit the resource budget to this host/ { step=1; next }
  step && /^        run: \|/ { body=1; next }
  body && /^      - name:/ { exit }
  body && /^          / { sub(/^          /, ""); print }
' "$here/../.forgejo/workflows/ci.yml" > "$work/budget.sh"
test -s "$work/budget.sh"
cat > "$work/bin/docker" <<'EOF'
#!/bin/sh
case "$*" in
  *NCPU*) echo "$STUB_CPUS" ;;
  *MemTotal*) echo "$STUB_MEMORY" ;;
  *) exit 1 ;;
esac
EOF
chmod +x "$work/bin/docker"
check() {
  local gib=$1 ceiling=$2 want=$3
  PATH="$work/bin:$PATH" STUB_CPUS=16 STUB_MEMORY=$((gib * 1073741824)) \
    CI_CPUS=12 CI_MEMORY="${ceiling}g" GITHUB_ENV="$work/env" \
    "$BASH" "$work/budget.sh"
  grep -qx "CI_SHARDS_AT_ONCE=$want" "$work/env"
  grep -qx 'CI_CPUS_HOST=12' "$work/env"
  rm "$work/env"
}
# Five shards hit the 23 GiB limit. Allow 6 GiB per shard, including children.
check 31 24 3
check 16 24 2
check 8 24 1
check 64 48 5
check 64 12 2
echo 'CI resource budget: all checks passed'
