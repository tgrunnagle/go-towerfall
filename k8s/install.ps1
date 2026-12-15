#Requires -Version 5.1
# Generates manifests from templates\ into generated\ and, with -Apply, applies them.
#
# Settings (environment variables or k8s\.env):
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
#                   prod cluster). Needs K8S_TUNNEL=false. When unset, -Apply
#                   deletes any existing ingress/towerfall.
#   K8S_BOT2        "true" (default) or "false"; other values are an error. With "false", bot2 is not
#                   rendered, and -Apply deletes any existing bot2 Deployment.
#   SIEM_OTLP_ENDPOINT
#                   Base URL of an OTLP/HTTP receiver that the backend sends its SIEM events
#                   to, e.g. http://collector.example.svc:4318 (default: none, which sends no events).
#                   Changing it restarts the backend, which ends the games in progress.
param(
    [switch]$Apply
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Load .env file if present (values already set in the environment win)
$EnvFile = Join-Path $ScriptDir ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match "^\s*([^#][^=]+)=(.*)$") {
            $name = $matches[1].Trim()
            if ([string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable($name, "Process"))) {
                [Environment]::SetEnvironmentVariable($name, $matches[2].Trim(), "Process")
            }
        }
    }
}

function Get-Setting([string]$Name, [string]$Default = "") {
    $value = [Environment]::GetEnvironmentVariable($Name, "Process")
    if ([string]::IsNullOrEmpty($value)) { return $Default }
    return $value
}

$Tunnel = (Get-Setting "K8S_TUNNEL" "true") -eq "true"
$Bot2Setting = Get-Setting "K8S_BOT2" "true"
# Anything else would skip bot2 and delete it on -Apply
if ($Bot2Setting -cne "true" -and $Bot2Setting -cne "false") {
    Write-Error "ERROR: K8S_BOT2 must be true or false, got '$Bot2Setting'"
    exit 1
}
$Bot2 = $Bot2Setting -ceq "true"
$IngressHost = Get-Setting "K8S_INGRESS_HOST"
$SiemEndpoint = Get-Setting "SIEM_OTLP_ENDPOINT"
$Context = Get-Setting "K8S_CONTEXT"

if ($IngressHost) {
    if ($Tunnel) {
        Write-Error "ERROR: K8S_INGRESS_HOST and K8S_TUNNEL=true cannot be used together: the Ingress serves the game on one hostname, the tunnel on API_DOMAIN and FRONTEND_DOMAIN. Set K8S_TUNNEL=false to use the Ingress, or unset K8S_INGRESS_HOST."
        exit 1
    }
    # It is substituted into YAML, so accept only a lowercase DNS name
    if ($IngressHost -cnotmatch '^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$') {
        Write-Error "ERROR: K8S_INGRESS_HOST '$IngressHost' is not a lowercase DNS name such as game.example.com"
        exit 1
    }
}

# It is substituted into YAML too. The pattern is the same as in install.sh, but ends in \z, as $
# also matches before a trailing newline. The message leaves the value out, as a refused one could
# hold a password
if ($SiemEndpoint -and $SiemEndpoint -cnotmatch '^https?://[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*(:[0-9]{1,5})?(/[A-Za-z0-9._~/-]*)?\z') {
    Write-Error "ERROR: SIEM_OTLP_ENDPOINT is not http:// or https:// with a lowercase host and an optional port and path, such as http://collector.example.svc:4318"
    exit 1
}

$Registry = Get-Setting "IMAGE_REGISTRY" "towerfall"
$Tag = Get-Setting "IMAGE_TAG" "latest"
$Values = [ordered]@{
    BACKEND_IMAGE      = Get-Setting "BACKEND_IMAGE" "$Registry/backend:$Tag"
    FRONTEND_IMAGE     = Get-Setting "FRONTEND_IMAGE" "$Registry/frontend:$Tag"
    BOT2_IMAGE         = Get-Setting "BOT2_IMAGE" "$Registry/bot2:$Tag"
    K8S_INGRESS_HOST   = $IngressHost
    SIEM_OTLP_ENDPOINT = $SiemEndpoint
}

if ($Tunnel) {
    foreach ($var in @("CF_TUNNEL_ID", "CF_ACCOUNT_TAG", "CF_TUNNEL_SECRET", "API_DOMAIN", "FRONTEND_DOMAIN")) {
        $value = Get-Setting $var
        if ([string]::IsNullOrEmpty($value)) {
            Write-Error "ERROR: Required variable $var is not set (needed for the Cloudflare tunnel). Copy .env.example to .env and fill in the values, or set K8S_TUNNEL=false"
            exit 1
        }
        $Values[$var] = $value
    }
    $Values["BACKEND_WS_URL_JS"] = "`"wss://$($Values['API_DOMAIN'])`""
    $Values["BACKEND_API_URL_JS"] = "`"https://$($Values['API_DOMAIN'])`""
    # The backend is public on API_DOMAIN; don't also expose it via FRONTEND_DOMAIN
    $Values["BACKEND_PROXY_LOCATIONS"] = '# (disabled: tunnel mode)'
} else {
    $Values["BACKEND_WS_URL_JS"] = '(location.protocol === "https:" ? "wss://" : "ws://") + location.host'
    $Values["BACKEND_API_URL_JS"] = 'location.origin'
    # One line so it substitutes cleanly into the indented nginx.conf block
    $Values["BACKEND_PROXY_LOCATIONS"] = 'location ^~ /api/ { proxy_pass http://backend-service:4000; proxy_set_header Host $host; } location = /ws { proxy_pass http://backend-service:4000; proxy_http_version 1.1; proxy_set_header Upgrade $http_upgrade; proxy_set_header Connection "upgrade"; proxy_set_header Host $host; proxy_read_timeout 3600s; }'
}

# Regenerate from scratch so no stale manifests are applied
$GeneratedDir = Join-Path $ScriptDir "generated"
if (Test-Path $GeneratedDir) { Remove-Item -Recurse -Force $GeneratedDir }
New-Item -ItemType Directory -Force -Path $GeneratedDir | Out-Null

# Substitute only our ${VAR} placeholders (nginx's $uri, $host, etc. must pass
# through untouched, which a general-purpose envsubst would not do)
$TemplatesDir = Join-Path $ScriptDir "templates"
$TunnelDir = Join-Path $TemplatesDir "tunnel"
$IngressDir = Join-Path $TemplatesDir "ingress"
$Bot2Template = Join-Path $TemplatesDir (Join-Path "deployments" "bot2.yaml")
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$filesProcessed = 0
Get-ChildItem -Path $TemplatesDir -Filter "*.yaml" -Recurse | ForEach-Object {
    if (-not $Tunnel -and $_.FullName.StartsWith($TunnelDir + [IO.Path]::DirectorySeparatorChar)) { return }
    if (-not $IngressHost -and $_.FullName.StartsWith($IngressDir + [IO.Path]::DirectorySeparatorChar)) { return }
    if (-not $Bot2 -and $_.FullName -eq $Bot2Template) { return }
    $relativePath = $_.FullName.Substring($TemplatesDir.Length + 1)
    $outputFile = Join-Path $GeneratedDir $relativePath
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outputFile) | Out-Null

    $content = [IO.File]::ReadAllText($_.FullName)
    foreach ($key in $Values.Keys) {
        $content = $content.Replace('${' + $key + '}', $Values[$key])
    }
    [IO.File]::WriteAllText($outputFile, $content, $Utf8NoBom)
    Write-Host "Generated: $outputFile"
    $filesProcessed++
}

if ($filesProcessed -eq 0) {
    Write-Error "ERROR: No YAML templates found in $TemplatesDir"
    exit 1
}
Write-Host "Processed $filesProcessed template files"

function Invoke-Kubectl {
    $kubectlArgs = @()
    if ($Context) { $kubectlArgs += @("--context", $Context) }
    & kubectl @kubectlArgs @args
    if ($LASTEXITCODE -ne 0) { throw "kubectl $($args -join ' ') failed with exit code $LASTEXITCODE" }
}

# Apply if -Apply flag provided
if ($Apply) {
    $target = if ($Context) { $Context } else { "(current context)" }
    Write-Host "Applying manifests to cluster $target..."
    Invoke-Kubectl apply -f (Join-Path $GeneratedDir "namespace.yaml")
    Invoke-Kubectl apply -f (Join-Path $GeneratedDir "configmaps")
    Invoke-Kubectl apply -f (Join-Path $GeneratedDir "services")
    Invoke-Kubectl apply -f (Join-Path $GeneratedDir "deployments")
    if ($Tunnel) {
        Invoke-Kubectl apply -f (Join-Path $GeneratedDir "tunnel")
    } else {
        # Remove a tunnel left over from an earlier tunnel deployment
        Invoke-Kubectl delete -n towerfall --ignore-not-found deployment/cloudflared configmap/cloudflared-config secret/cloudflare-tunnel-credentials
    }
    if ($IngressHost) {
        Invoke-Kubectl apply -f (Join-Path $GeneratedDir "ingress")
    } else {
        # Remove an Ingress left over from an earlier ingress-mode deployment
        Invoke-Kubectl delete -n towerfall --ignore-not-found ingress/towerfall
    }
    if (-not $Bot2) {
        # Remove a bot2 left over from an earlier deployment with it
        Invoke-Kubectl delete -n towerfall --ignore-not-found deployment/bot2
    }
    # config.js and nginx.conf are mounted with subPath, which never picks up
    # ConfigMap changes, so restart the frontend to load the applied config
    Invoke-Kubectl rollout restart -n towerfall deployment/frontend
    Write-Host "Deployment complete!"
}
