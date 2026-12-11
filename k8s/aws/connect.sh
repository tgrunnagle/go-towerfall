# Opens the SSM tunnel to the prod node's Kubernetes API. Sourced by
# `task aws:connect` after lib.sh, with KUBECONFIG_FILE set.
#
# It fetches the admin kubeconfig into KUBECONFIG_FILE (never printing it),
# renames its context to towerfall-prod, then runs the port-forwarding session
# in the foreground on a free local port and points the kubeconfig at that
# port once the session reports it. Ctrl-C closes the session and frees the port.
set -e
aws_init
require_node

if ! session-manager-plugin --version >/dev/null 2>&1; then
  echo "The Session Manager plugin for the AWS CLI is not installed or not on PATH. See k8s/AWS.md, Prerequisites." >&2
  exit 1
fi

# Create the file owner-only before the credentials go into it.
rm -f "$KUBECONFIG_FILE"
: > "$KUBECONFIG_FILE"
chmod 600 "$KUBECONFIG_FILE" 2>/dev/null || true
if ! aws_text ssm get-parameter --name "$KUBECONFIG_PARAM" --with-decryption \
  --query Parameter.Value > "$KUBECONFIG_FILE"; then
  rm -f "$KUBECONFIG_FILE"
  echo "Could not read $KUBECONFIG_PARAM. Has setup finished? See 'task aws:status'." >&2
  exit 1
fi
# k3s names its cluster, user, and context "default".
kubectl config --kubeconfig "$KUBECONFIG_FILE" rename-context default towerfall-prod >/dev/null

echo "Opening an SSM tunnel to $NODE_ID:6443. Leave this running; Ctrl-C closes it."
# localPortNumber=0 lets the session pick a free local port; it reports the
# port it chose as "Port <n> opened for sessionId <id>.". The pipeline's exit
# status is the reader's, not the session's, so the reader fails when the
# session ended without opening the tunnel.
aws ssm start-session --target "$NODE_ID" --document-name AWS-StartPortForwardingSession \
  --parameters portNumber=6443,localPortNumber=0 | {
  opened=""
  while IFS= read -r line; do
    line=${line//$CR/}
    case "$line" in
      "Port "*" opened for sessionId "*)
        port=${line#Port }
        port=${port%% *}
        opened=1
        kubectl config --kubeconfig "$KUBECONFIG_FILE" set-cluster default \
          --server "https://127.0.0.1:$port" >/dev/null
        echo "Tunnel open on 127.0.0.1:$port. From the repository root, in another terminal:"
        echo ""
        echo "  kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod get nodes"
        echo ""
        ;;
      *) echo "$line" ;;
    esac
  done
  if [ -z "$opened" ]; then
    echo "The SSM session did not open a tunnel (see the error above). 'task aws:status' shows whether the node is running and its SSM agent Online." >&2
    exit 1
  fi
}
