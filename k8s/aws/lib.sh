# Shared names and helpers for the aws:* tasks (see k8s/AWS.md).
#
# The tasks source this file in Task's built-in shell, which is the same on
# Linux, macOS, and Windows. Only shell builtins and Task's core utilities
# (cat, rm, mkdir, chmod, ...) are available everywhere, so beyond those the
# scripts call only aws, gh, kubectl, and the Session Manager plugin: no sed,
# grep, awk, or jq. The one exception is pause, below, which runs sleep, or
# PowerShell's Start-Sleep where there is no sleep (Windows).

# The tasks pass AWS_PROFILE and AWS_REGION from their command line as
# TASK_AWS_PROFILE and TASK_AWS_REGION (empty when not given); those override
# the environment and k8s/.env.
if [ -n "${TASK_AWS_PROFILE:-}" ]; then export AWS_PROFILE="$TASK_AWS_PROFILE"; fi
if [ -n "${TASK_AWS_REGION:-}" ]; then export AWS_REGION="$TASK_AWS_REGION"; fi

# Every AWS resource of the prod stack carries this tag. Tasks find resources
# by it, not by a local state file, so any checkout can inspect or destroy the stack.
STACK_TAG_KEY=towerfall:stack
STACK_TAG_VALUE=prod
STACK_FILTER="Name=tag:$STACK_TAG_KEY,Values=$STACK_TAG_VALUE"
STACK_TAGS="{Key=$STACK_TAG_KEY,Value=$STACK_TAG_VALUE}"
NAME_PREFIX=towerfall-prod

NODE_ROLE=towerfall-prod-node
NODE_PROFILE=towerfall-prod-node
DEPLOY_ROLE=towerfall-prod-deploy
# Also set in user-data.sh, which runs on the node and cannot source this
# file: keep the two the same.
KUBECONFIG_PARAM=/towerfall/prod/kubeconfig
BUDGET_NAME=towerfall-prod
GH_ENVIRONMENT=prod
OIDC_HOST=token.actions.githubusercontent.com

CR=$(printf '\r')

# The AWS CLI on Windows encodes redirected output in the console's code page
# and fails on characters outside it (k3s logs hold some). Make it UTF-8.
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

# aws_text ARGS...: run the AWS CLI with text output and print the result
# without a trailing newline. Strips the carriage returns the CLI writes on
# Windows, and prints nothing for a null result ("None").
aws_text() {
  _aws_out=$(aws --output text "$@") || return $?
  _aws_out=${_aws_out//$CR/}
  if [ "$_aws_out" = "None" ]; then _aws_out=""; fi
  printf '%s' "$_aws_out"
}

# pause SECONDS: sleep, also where no sleep binary exists (Windows).
pause() {
  sleep "$1" 2>/dev/null || powershell -NoProfile -Command "Start-Sleep -Seconds $1"
}

# aws_init: resolve the region and account the AWS CLI will use, and export
# AWS_REGION so every later call uses the same region.
aws_init() {
  if ! aws --version >/dev/null 2>&1; then
    echo "The AWS CLI v2 is not installed or not on PATH. See k8s/AWS.md, Prerequisites." >&2
    return 1
  fi
  AWS_REGION=${AWS_REGION:-${AWS_DEFAULT_REGION:-}}
  if [ -z "$AWS_REGION" ]; then
    AWS_REGION=$(aws_text configure get region) || AWS_REGION=""
  fi
  if [ -z "$AWS_REGION" ]; then
    echo "No AWS region: set AWS_REGION in k8s/.env, or a region in the AWS_PROFILE's config." >&2
    return 1
  fi
  export AWS_REGION
  ACCOUNT_ID=$(aws_text sts get-caller-identity --query Account) || {
    echo "AWS credentials are not usable (aws sts get-caller-identity failed). Log in (aws sso login), or set AWS_PROFILE in k8s/.env." >&2
    return 1
  }
}

# Lookups by the stack tag. Each prints IDs separated by whitespace, or nothing.
find_instances() {
  aws_text ec2 describe-instances \
    --filters "$STACK_FILTER" Name=instance-state-name,Values=pending,running,stopping,stopped \
    --query 'Reservations[].Instances[].InstanceId'
}
find_addresses() {
  aws_text ec2 describe-addresses --filters "$STACK_FILTER" --query 'Addresses[].AllocationId'
}
find_vpcs() {
  aws_text ec2 describe-vpcs --filters "$STACK_FILTER" --query 'Vpcs[].VpcId'
}

# node_instance: the ID of the stack's node, or nothing. Fails when there is
# more than one, which only a manual launch with the stack tag can cause.
node_instance() {
  _ids=$(find_instances) || return $?
  set -- $_ids
  if [ $# -gt 1 ]; then
    echo "More than one instance carries $STACK_TAG_KEY=$STACK_TAG_VALUE: $*" >&2
    return 1
  fi
  printf '%s' "${1:-}"
}

# require_node: like node_instance, but fails with a hint when there is no node.
require_node() {
  NODE_ID=$(node_instance) || return $?
  if [ -z "$NODE_ID" ]; then
    echo "No prod node found in $AWS_REGION. Create it with 'task aws:cluster-setup PROD_HOST=...'." >&2
    return 1
  fi
}
