#!/bin/bash
# Runs every local suite once, for `task verify`, from the repository root:
#   1. side by side: lint, format and type checks, the unit suites, the docs check, and a
#      `task compose` deployment of this checkout, then the frontend build
#   2. the bot2 integration tests (not slow) against that deployment
#   3. the browser tests, by themselves: they play in real time, and a busy machine fails them
# A failed suite doesn't stop the others. Each suite's output goes to .verify/<suite>.log; the
# summary (also in .verify/summary.txt) has the commit, and each suite's exit code, time and
# last result line. Exits 1 if a suite failed. Leaves the deployment up (task compose:down).
# Runs on the bash 3.2 macOS ships.
set -u

out=.verify
mkdir -p "$out"
rm -f "$out"/*.log "$out"/*.result "$out/summary.txt"

# run <suite> <command...>: runs it, and records "<exit code> <seconds>"
run() {
  local name=$1 start=$SECONDS code=0
  shift
  "$@" > "$out/$name.log" 2>&1 || code=$?
  echo "$code $((SECONDS - start))" > "$out/$name.result"
  echo "$name: exit $code, $((SECONDS - start)) s"
  return "$code"
}

skip() {
  echo "skipped" > "$out/$1.result"
  echo "$1: skipped, $2"
}

bot2_static() {
  local code=0
  task bot2:lint || code=1
  task bot2:format:check || code=1
  task bot2:typecheck || code=1
  return "$code"
}

# The build rewrites frontend/public/config.js, which the frontend image is built from, so it
# waits for the deployment. Puts the file back if it had no changes before.
deploy_and_build() {
  local code=0 clean=0
  run compose task compose || code=1
  if git diff --quiet -- frontend/public/config.js; then clean=1; fi
  run fe-build task fe:build
  if [ "$clean" = 1 ]; then git checkout -q -- frontend/public/config.js; fi
  return "$code"
}

commit=$(git rev-parse --short HEAD)
if [ -n "$(git status --porcelain)" ]; then commit="$commit with uncommitted changes"; fi
echo "Verifying $commit; logs in $out/"

# Once here, so that the bot2 tasks below find nothing to install
task bot2:install > "$out/bot2-install.log" 2>&1

run be-check task be:check &
run be-lint task be:lint &
run bot2-static bot2_static &
run bot2-unit task bot2:test:unit &
run fe-unit task fe:test:unit &
run docs task docs:check &
deploy_and_build &
deployment=$!
deployed=1
wait "$deployment" || deployed=0
wait

if [ "$deployed" = 1 ]; then
  . ./.compose-deployment.env
  export TOWERFALL_REQUIRE_SERVER=1
  export TOWERFALL_SERVER_URL="http://localhost:$DEPLOY_BACKEND_PORT"
  run bot2-integration task bot2:test:integration:fast
  run e2e task fe:test:e2e
else
  skip bot2-integration "the deployment failed"
  skip e2e "the deployment failed"
fi

{
  echo ""
  echo "Commit: $commit"
  for name in be-check be-lint bot2-static bot2-unit fe-unit fe-build docs compose bot2-integration e2e; do
    read -r code seconds < "$out/$name.result"
    if [ "$code" = skipped ]; then
      echo "$name: SKIPPED"
      continue
    fi
    # The runner's own count of tests, where the suite has one
    last=$(grep -aE '^(=+ )?[0-9]+ (passed|failed).* in |^ +[0-9]+ (passed|failed|flaky)|^. (pass|fail) [0-9]+' "$out/$name.log" |
      tr -d '\r=' | tr -s ' ' | tr '\n' ' ')
    echo "$name: exit $code, $seconds s${last:+, $last}"
  done
} > "$out/summary.txt"
failed=0
if grep -qE ': (SKIPPED|exit [1-9])' "$out/summary.txt"; then failed=1; fi
cat "$out/summary.txt"
exit "$failed"
