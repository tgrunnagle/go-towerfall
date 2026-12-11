#!/bin/bash
# User data for the towerfall prod node (Amazon Linux 2023), run once by
# cloud-init on first boot. Its output lands in /var/log/cloud-init-output.log.
#
# It installs a pinned k3s, configures the bundled Traefik for Let's Encrypt,
# and installs a unit that copies the admin kubeconfig to SSM Parameter Store
# after every k3s start. See k8s/AWS.md.
set -euo pipefail

# aws:install-tools installs kubectl at this minor (AWS_KUBECTL_MINOR in
# Taskfile.yml); bump the two together. K3S_INSTALL_SHA256 is the sha256 of
# install.sh at this tag, so a new version needs a new sum.
K3S_VERSION="v1.33.4+k3s1"
K3S_INSTALL_SHA256="9ca7930c31179d83bc13de20078fd8ad3e1ee00875b31f39a7e524ca4ef7d9de"
# Must match KUBECONFIG_PARAM in k8s/aws/lib.sh, which aws:connect reads and
# setup's IAM grants name.
KUBECONFIG_PARAM="/towerfall/prod/kubeconfig"

# Traefik: a Let's Encrypt HTTP-01 resolver named "le", ACME storage on a
# persistent local-path volume (so a restart keeps the certificate), and an
# HTTP-to-HTTPS redirect. k3s applies this when it deploys its Traefik chart.
mkdir -p /var/lib/rancher/k3s/server/manifests
cat > /var/lib/rancher/k3s/server/manifests/traefik-config.yaml <<'EOF'
apiVersion: helm.cattle.io/v1
kind: HelmChartConfig
metadata:
  name: traefik
  namespace: kube-system
spec:
  valuesContent: |-
    persistence:
      enabled: true
      storageClass: local-path
      accessMode: ReadWriteOnce
      size: 128Mi
      path: /data
    deployment:
      initContainers:
        # Traefik refuses an acme.json readable by others.
        - name: volume-permissions
          image: busybox:1.36.1@sha256:73aaf090f3d85aa34ee199857f03fa3a95c8ede2ffd4cc2cdb5b94e566b11662
          command: ["sh", "-c", "touch /data/acme.json && chmod 600 /data/acme.json"]
          securityContext:
            runAsNonRoot: true
            runAsUser: 65532
            runAsGroup: 65532
          volumeMounts:
            - name: data
              mountPath: /data
    additionalArguments:
      - --certificatesresolvers.le.acme.storage=/data/acme.json
      - --certificatesresolvers.le.acme.httpchallenge.entrypoint=web
      # The public port, not the entrypoint name: websecure listens on 8443 in the pod.
      - --entrypoints.web.http.redirections.entrypoint.to=:443
      - --entrypoints.web.http.redirections.entrypoint.scheme=https
      - --entrypoints.web.http.redirections.entrypoint.permanent=true
EOF

# Copies the admin kubeconfig to SSM. k3s rewrites it at start when it rotates
# certificates, so running after every start keeps the stored copy current.
cat > /usr/local/bin/towerfall-publish-kubeconfig <<EOF
#!/bin/bash
set -euo pipefail
kubeconfig=/etc/rancher/k3s/k3s.yaml
for _ in \$(seq 60); do
  [ -s "\$kubeconfig" ] && break
  sleep 2
done
size=\$(stat -c %s "\$kubeconfig")
if [ "\$size" -gt 4096 ]; then
  echo "\$kubeconfig is \$size bytes, over the 4096-byte limit of a standard-tier SSM parameter; not publishing it to $KUBECONFIG_PARAM" >&2
  exit 1
fi
token=\$(curl -sSf -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
region=\$(curl -sSf -H "X-aws-ec2-metadata-token: \$token" http://169.254.169.254/latest/meta-data/placement/region)
aws ssm put-parameter --region "\$region" --name "$KUBECONFIG_PARAM" --type SecureString --overwrite \
  --value "file://\$kubeconfig" >/dev/null
echo "Published \$kubeconfig (\$size bytes) to $KUBECONFIG_PARAM"
EOF
chmod 755 /usr/local/bin/towerfall-publish-kubeconfig

cat > /etc/systemd/system/towerfall-publish-kubeconfig.service <<'EOF'
[Unit]
Description=Publish the k3s admin kubeconfig to SSM Parameter Store
After=k3s.service

[Service]
Type=oneshot
ExecStart=/usr/local/bin/towerfall-publish-kubeconfig
Restart=on-failure
RestartSec=15

[Install]
WantedBy=k3s.service
EOF
systemctl daemon-reload
# WantedBy=k3s.service starts the unit each time k3s starts, at boot and on restart.
systemctl enable towerfall-publish-kubeconfig.service

# k3s, from the install script at the same pinned tag. The SELinux RPM is
# skipped: Amazon Linux 2023 runs SELinux permissive and k3s's RPM repo has no
# build for it.
# User data runs only once, so both downloads retry: the node's public IP
# changes when setup associates the Elastic IP, which can drop a download.
curl -sSfL --retry 10 --retry-all-errors --retry-delay 5 \
  "https://raw.githubusercontent.com/k3s-io/k3s/${K3S_VERSION/+/%2B}/install.sh" -o /tmp/k3s-install.sh
echo "$K3S_INSTALL_SHA256  /tmp/k3s-install.sh" | sha256sum --check --quiet
for attempt in 1 2 3 4 5; do
  if INSTALL_K3S_VERSION="$K3S_VERSION" \
    INSTALL_K3S_SKIP_SELINUX_RPM=true \
    INSTALL_K3S_SELINUX_WARN=true \
    sh /tmp/k3s-install.sh server --write-kubeconfig-mode 600; then
    break
  fi
  if [ "$attempt" -eq 5 ]; then
    echo "k3s install failed 5 times; giving up" >&2
    exit 1
  fi
  echo "k3s install failed (attempt $attempt); retrying in 15s" >&2
  sleep 15
done
rm -f /tmp/k3s-install.sh
echo "towerfall prod node: k3s $K3S_VERSION installed"
