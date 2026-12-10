#Requires -Version 5.1
# Generates manifests from templates\ into generated\ and, with -Apply, applies them.
#
# Settings (environment variables or k8s\.env):
#   IMAGE_REGISTRY  Image name prefix (default: towerfall)
#   IMAGE_TAG       Image tag (default: latest)
#   K8S_CONTEXT     kubectl context to apply to (default: kubectl's current context)
#   K8S_TUNNEL      "true" to deploy the Cloudflare tunnel (default: true). Requires
#                   CF_TUNNEL_ID, CF_ACCOUNT_TAG, CF_TUNNEL_SECRET, API_DOMAIN and
#                   FRONTEND_DOMAIN. With "false", the frontend reaches the backend
#                   through its own origin (nginx proxies /api/ and /ws).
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
$Context = Get-Setting "K8S_CONTEXT"

$Values = [ordered]@{
    IMAGE_REGISTRY = Get-Setting "IMAGE_REGISTRY" "towerfall"
    IMAGE_TAG      = Get-Setting "IMAGE_TAG" "latest"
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
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$filesProcessed = 0
Get-ChildItem -Path $TemplatesDir -Filter "*.yaml" -Recurse | ForEach-Object {
    if (-not $Tunnel -and $_.FullName.StartsWith($TunnelDir + [IO.Path]::DirectorySeparatorChar)) { return }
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
    # config.js and nginx.conf are mounted with subPath, which never picks up
    # ConfigMap changes, so restart the frontend to load the applied config
    Invoke-Kubectl rollout restart -n towerfall deployment/frontend
    Write-Host "Deployment complete!"
}
