#!/bin/bash
# Generates manifests from templates/ into generated/ and, with --apply, applies them.
#
# Settings (environment variables or k8s/.env):
#   IMAGE_REGISTRY  Image name prefix (default: towerfall)
#   IMAGE_TAG       Image tag (default: latest)
#   BACKEND_IMAGE, FRONTEND_IMAGE, BOT2_IMAGE
#                   Full image references (default: ${IMAGE_REGISTRY}/<name>:${IMAGE_TAG}),
#                   e.g. a digest such as ghcr.io/owner/repo/backend@sha256:...
#   K8S_CONTEXT     kubectl context to apply to (default: kubectl's current context)
#   K8S_TUNNEL      "true" to deploy the Cloudflare tunnel (default: true). Requires
#                   CF_TUNNEL_ID, CF_ACCOUNT_TAG, CF_TUNNEL_SECRET, API_DOMAIN and
#                   FRONTEND_DOMAIN. With "false", the frontend reaches the backend
#                   through its own origin (nginx proxies /api/ and /ws).
#   K8S_INGRESS_HOST
#                   Hostname to serve the frontend on through an Ingress for Traefik,
#                   with a certificate from its Let's Encrypt resolver "le" (the AWS
#                   prod cluster). Needs K8S_TUNNEL=false. When unset, --apply
#                   deletes any existing ingress/towerfall.
#   K8S_BOT2        "true" (default) or "false"; other values are an error. With "false", bot2 is not
#                   rendered, and --apply deletes any existing bot2 Deployment.
#   SIEM_OTLP_ENDPOINT
#                   Base URL of an OTLP/HTTP receiver that the backend sends its SIEM events
#                   to, e.g. http://collector.example.svc:4318 (default: none, which sends no events).
#                   Changing it restarts the backend, which ends the games in progress.
set -euo pipefail

# Validate envsubst is available
command -v envsubst >/dev/null 2>&1 || {
  echo "ERROR: envsubst not found. Install it with: task k8s:install-envsubst"
  exit 1
}

# Load .env file if present. Settings already in the environment (e.g. passed by
# the k8s:* tasks) win over .env, matching install.ps1.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETTINGS=(IMAGE_REGISTRY IMAGE_TAG BACKEND_IMAGE FRONTEND_IMAGE BOT2_IMAGE
  K8S_CONTEXT K8S_TUNNEL K8S_INGRESS_HOST K8S_BOT2 SIEM_OTLP_ENDPOINT
  CF_TUNNEL_ID CF_ACCOUNT_TAG CF_TUNNEL_SECRET API_DOMAIN FRONTEND_DOMAIN)
if [[ -f "$SCRIPT_DIR/.env" ]]; then
  preset=()
  for var in "${SETTINGS[@]}"; do
    if [[ -n "${!var:-}" ]]; then preset+=("$var=${!var}"); fi
  done
  set -a
  source "$SCRIPT_DIR/.env"
  set +a
  for kv in "${preset[@]+"${preset[@]}"}"; do export "$kv"; done
fi

export IMAGE_REGISTRY="${IMAGE_REGISTRY:-towerfall}"
export IMAGE_TAG="${IMAGE_TAG:-latest}"
export BACKEND_IMAGE="${BACKEND_IMAGE:-$IMAGE_REGISTRY/backend:$IMAGE_TAG}"
export FRONTEND_IMAGE="${FRONTEND_IMAGE:-$IMAGE_REGISTRY/frontend:$IMAGE_TAG}"
export BOT2_IMAGE="${BOT2_IMAGE:-$IMAGE_REGISTRY/bot2:$IMAGE_TAG}"
K8S_TUNNEL="${K8S_TUNNEL:-true}"
K8S_BOT2="${K8S_BOT2:-true}"
export K8S_INGRESS_HOST="${K8S_INGRESS_HOST:-}"
export SIEM_OTLP_ENDPOINT="${SIEM_OTLP_ENDPOINT:-}"

# Anything else would skip bot2 and delete it on --apply
if [[ "$K8S_BOT2" != "true" && "$K8S_BOT2" != "false" ]]; then
  echo "ERROR: K8S_BOT2 must be true or false, got '$K8S_BOT2'"
  exit 1
fi

if [[ -n "$K8S_INGRESS_HOST" ]]; then
  if [[ "$K8S_TUNNEL" == "true" ]]; then
    echo "ERROR: K8S_INGRESS_HOST and K8S_TUNNEL=true cannot be used together: the Ingress"
    echo "serves the game on one hostname, the tunnel on API_DOMAIN and FRONTEND_DOMAIN."
    echo "Set K8S_TUNNEL=false to use the Ingress, or unset K8S_INGRESS_HOST."
    exit 1
  fi
  # It is substituted into YAML, so accept only a lowercase DNS name
  if ! [[ "$K8S_INGRESS_HOST" =~ ^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$ ]]; then
    echo "ERROR: K8S_INGRESS_HOST '$K8S_INGRESS_HOST' is not a lowercase DNS name such as game.example.com"
    exit 1
  fi
fi

# It is substituted into YAML too. The pattern is the same as in install.ps1. The message leaves
# the value out, as a refused one could hold a password
if [[ -n "$SIEM_OTLP_ENDPOINT" ]] &&
  ! [[ "$SIEM_OTLP_ENDPOINT" =~ ^https?://[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*(:[0-9]{1,5})?(/[A-Za-z0-9._~/-]*)?$ ]]; then
  echo "ERROR: SIEM_OTLP_ENDPOINT is not http:// or https:// with a lowercase host and an optional port and path, such as http://collector.example.svc:4318"
  exit 1
fi

KUBECTL=(kubectl)
if [[ -n "${K8S_CONTEXT:-}" ]]; then
  KUBECTL+=(--context "$K8S_CONTEXT")
fi

SUBST_VARS=(BACKEND_IMAGE FRONTEND_IMAGE BOT2_IMAGE K8S_INGRESS_HOST SIEM_OTLP_ENDPOINT BACKEND_WS_URL_JS BACKEND_API_URL_JS BACKEND_PROXY_LOCATIONS)

if [[ "$K8S_TUNNEL" == "true" ]]; then
  TUNNEL_VARS=(CF_TUNNEL_ID CF_ACCOUNT_TAG CF_TUNNEL_SECRET API_DOMAIN FRONTEND_DOMAIN)
  for var in "${TUNNEL_VARS[@]}"; do
    if [[ -z "${!var:-}" ]]; then
      echo "ERROR: Required variable $var is not set (needed for the Cloudflare tunnel)"
      echo "Copy .env.example to .env and fill in the values, or set K8S_TUNNEL=false"
      exit 1
    fi
  done
  SUBST_VARS+=("${TUNNEL_VARS[@]}")
  export BACKEND_WS_URL_JS="\"wss://${API_DOMAIN}\""
  export BACKEND_API_URL_JS="\"https://${API_DOMAIN}\""
  # The backend is public on API_DOMAIN; don't also expose it via FRONTEND_DOMAIN
  export BACKEND_PROXY_LOCATIONS='# (disabled: tunnel mode)'
else
  export BACKEND_WS_URL_JS='(location.protocol === "https:" ? "wss://" : "ws://") + location.host'
  export BACKEND_API_URL_JS='location.origin'
  # One line so it substitutes cleanly into the indented nginx.conf block
  export BACKEND_PROXY_LOCATIONS='location ^~ /api/ { proxy_pass http://backend-service:4000; proxy_set_header Host $host; } location = /ws { proxy_pass http://backend-service:4000; proxy_http_version 1.1; proxy_set_header Upgrade $http_upgrade; proxy_set_header Connection "upgrade"; proxy_set_header Host $host; proxy_read_timeout 3600s; }'
fi

# Regenerate from scratch so no stale manifests are applied
rm -rf "$SCRIPT_DIR/generated"
mkdir -p "$SCRIPT_DIR/generated"

# Process templates with envsubst, substituting only our variables (nginx's
# $uri, $host, etc. must pass through untouched)
export_vars=$(printf '${%s} ' "${SUBST_VARS[@]}")
files_processed=0
while IFS= read -r -d '' template; do
  relative_path="${template#$SCRIPT_DIR/templates/}"
  if [[ "$relative_path" == tunnel/* && "$K8S_TUNNEL" != "true" ]]; then
    continue
  fi
  if [[ "$relative_path" == ingress/* && -z "$K8S_INGRESS_HOST" ]]; then
    continue
  fi
  if [[ "$relative_path" == deployments/bot2.yaml && "$K8S_BOT2" != "true" ]]; then
    continue
  fi
  output_file="$SCRIPT_DIR/generated/$relative_path"
  mkdir -p "$(dirname "$output_file")"
  envsubst "$export_vars" < "$template" > "$output_file"
  echo "Generated: $output_file"
  files_processed=$((files_processed + 1))
done < <(find "$SCRIPT_DIR/templates" -name "*.yaml" -print0)

# Validate at least one file was processed
if [[ $files_processed -eq 0 ]]; then
  echo "ERROR: No YAML templates found in $SCRIPT_DIR/templates"
  exit 1
fi
echo "Processed $files_processed template files"

# Apply if --apply flag provided
if [[ "${1:-}" == "--apply" ]]; then
  echo "Applying manifests to cluster ${K8S_CONTEXT:-(current context)}..."
  "${KUBECTL[@]}" apply -f "$SCRIPT_DIR/generated/namespace.yaml"
  "${KUBECTL[@]}" apply -f "$SCRIPT_DIR/generated/configmaps/"
  "${KUBECTL[@]}" apply -f "$SCRIPT_DIR/generated/services/"
  "${KUBECTL[@]}" apply -f "$SCRIPT_DIR/generated/deployments/"
  if [[ "$K8S_TUNNEL" == "true" ]]; then
    "${KUBECTL[@]}" apply -f "$SCRIPT_DIR/generated/tunnel/"
  else
    # Remove a tunnel left over from an earlier tunnel deployment
    "${KUBECTL[@]}" delete -n towerfall --ignore-not-found \
      deployment/cloudflared configmap/cloudflared-config secret/cloudflare-tunnel-credentials
  fi
  if [[ -n "$K8S_INGRESS_HOST" ]]; then
    "${KUBECTL[@]}" apply -f "$SCRIPT_DIR/generated/ingress/"
  else
    # Remove an Ingress left over from an earlier ingress-mode deployment
    "${KUBECTL[@]}" delete -n towerfall --ignore-not-found ingress/towerfall
  fi
  if [[ "$K8S_BOT2" != "true" ]]; then
    # Remove a bot2 left over from an earlier deployment with it
    "${KUBECTL[@]}" delete -n towerfall --ignore-not-found deployment/bot2
  fi
  # config.js and nginx.conf are mounted with subPath, which never picks up
  # ConfigMap changes, so restart the frontend to load the applied config
  "${KUBECTL[@]}" rollout restart -n towerfall deployment/frontend
  echo "Deployment complete!"
fi
