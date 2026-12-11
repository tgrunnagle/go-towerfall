# AWS prod cluster

Production runs on one EC2 instance in AWS, at the lowest running cost that still serves HTTPS:

- **The node**: one On-Demand `t4g.small` (arm64, 2 GiB) running [k3s](https://k3s.io). It runs the Kubernetes control plane and every workload.
- **Ingress**: k3s's bundled Traefik. It listens on ports 80 and 443 of the node's Elastic IP, gets certificates from Let's Encrypt (HTTP-01), and redirects HTTP to HTTPS.
- **Access**: no SSH, and no public Kubernetes API. The security group admits only TCP 80 and 443. Operators and CI reach the Kubernetes API through an SSM port-forwarding session to the node's `127.0.0.1:6443`.
- **DNS**: one A record at your own DNS provider points the prod hostname at the Elastic IP. There is no Route 53.

The **prod stack** is every AWS resource tagged `towerfall:stack=prod`. The `aws:*` tasks find resources by that tag (IAM roles, the SSM parameter, and the budget by their fixed names), not by a local state file, so any checkout can inspect or destroy the stack. Unlike the per-checkout kind and compose deployments, the prod stack is one fixed, shared stack.

The tasks cost money or delete things. Coding agents run them only when the user asks.

Deploying the game onto the cluster is #141. This page covers the cluster itself.

## Prerequisites

- [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html), logged in to the account (`aws sso login --profile <profile>`, then `aws sts get-caller-identity --profile <profile>` works).
- The [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html) for the AWS CLI, for `aws:connect` and `aws:shell`.
- [kubectl](https://kubernetes.io/docs/tasks/tools/), within one minor version of the cluster's k3s (v1.33, so v1.32 to v1.34).
- [Task](https://taskfile.dev).
- [GitHub CLI](https://cli.github.com) (`gh`), logged in with admin rights on the repository. Setup creates the `prod` environment and its variables.

`task aws:install-tools` installs whichever of the AWS CLI, the Session Manager plugin, `gh`, and `kubectl` are missing (winget on Windows, Homebrew on macOS, and the official packages and binaries with `sudo` on Linux), and reminds you to run `gh auth login` if `gh` is not logged in. Open a new terminal afterwards so the new `PATH` applies. Task itself has to be installed first.

On Linux it checks every download before installing it: the AWS CLI against the AWS CLI team's PGP signature (their public key is [`aws/awscli-public-key.asc`](aws/awscli-public-key.asc), and `gpg` must be installed), the Session Manager plugin against the sha256 sums of a pinned version, `kubectl` against its published sha256 at the k3s minor version, and `gh` through GitHub's signed package repository. winget and Homebrew install the latest `kubectl`; if it drifts more than one minor version from the cluster, install a matching one.

The tasks run in Task's built-in shell, so they work the same from Windows PowerShell and from a Linux or macOS shell.

## Configuration

Account-specific settings live in `k8s/.env`, which is gitignored, next to the Cloudflare tunnel settings. The repository is public: keep real hostnames, profiles, and email addresses out of committed files. Copy `k8s/.env.example` to `k8s/.env` (or, if you already have one, add its AWS section) and fill in your values:

```bash
cp k8s/.env.example k8s/.env
```

The `aws:*` tasks read it; a variable already set in the environment, or given on the task command line (`task aws:cluster-setup PROD_HOST=...`), overrides it.

| Variable | Default | Meaning |
|-------|---------|---------|
| `PROD_HOST` | required | The hostname the game will be served on |
| `INSTANCE_TYPE` | `t4g.small` | EC2 instance type; the AMI follows its architecture |
| `BUDGET_EMAIL` | none | When set, creates a monthly AWS Budget that emails this address at 80% of actual spend and 100% of forecast spend. Each setup run makes this the alerts' only recipient, removing any other address (including ones added in the console) |
| `BUDGET_USD` | `25` | The budget's monthly limit, in US dollars |
| `AWS_PROFILE`, `AWS_REGION` | the AWS CLI's | Which AWS CLI profile (account) and region to use |

## Setup

```bash
task aws:cluster-setup
```

Setup is idempotent. Each step looks its resource up and creates it only if it is missing, and prints `created` or `exists` for each one. A run that fails or is interrupted with Ctrl-C resumes where it stopped when run again. One failure is not resumed: the node's user data, which installs k3s, runs only on the node's first boot, so a re-run does not retry a failed k3s install on an existing node. Setup then times out waiting for the kubeconfig, and `task aws:logs` shows the failure; terminate the node (or run `task aws:cluster-destroy CONFIRM=prod`) and run setup again. When setup launches a new node it first deletes any kubeconfig parameter left by an earlier one, so it waits for the new node's own. A run on a complete stack creates nothing, and brings the deploy role's policies, the GitHub environment, and (with `BUDGET_EMAIL` set) the budget's limit and alert recipients back to what setup defines.

It creates:

- A VPC (`10.40.0.0/16`) with one public subnet, an internet gateway, and a route table.
- A security group with inbound TCP 80 and 443 from anywhere, and nothing else.
- The node role and instance profile `towerfall-prod-node`: `AmazonSSMManagedInstanceCore`, plus `ssm:PutParameter` on `/towerfall/prod/kubeconfig` only.
- The node: the latest Amazon Linux 2023 AMI, IMDSv2 required with a hop limit of 1 (so pods cannot reach the node role's credentials), an encrypted 20 GiB gp3 root volume, and termination protection off so destroy works.
- An Elastic IP associated with the node.
- Deploy access for GitHub Actions:
  - the account's IAM OIDC provider for `token.actions.githubusercontent.com`, reused if it already exists;
  - the role `towerfall-prod-deploy`, which only a workflow job in this repository's `prod` environment can assume (`StringEquals` on `aud` = `sts.amazonaws.com` and `sub` = `repo:tgrunnagle/go-towerfall:environment:prod`). It can describe instances, start port-forwarding sessions (and no other session document) to instances tagged `towerfall:stack=prod`, end its own sessions, and read the kubeconfig parameter. The port-forwarding document accepts any port, so the role can reach any port the node listens on, not only the Kubernetes API on 6443. That grants nothing beyond the cluster-admin kubeconfig it can already read.
- The GitHub environment `prod`, deployable from `main` only, with the variables `AWS_ROLE_ARN`, `AWS_REGION`, and `PROD_HOST`.
- With `BUDGET_EMAIL`, the budget `towerfall-prod`.

The node's user data ([`aws/user-data.sh`](aws/user-data.sh)) installs a pinned k3s release, configures Traefik through a `HelmChartConfig`, and installs the systemd unit `towerfall-publish-kubeconfig`. That unit runs after every k3s start and copies the admin kubeconfig, whose server is `https://127.0.0.1:6443`, to the SecureString parameter `/towerfall/prod/kubeconfig`.

Setup waits until the node is registered with SSM and the kubeconfig parameter exists, then prints the Elastic IP and the DNS record to create:

```
Create this DNS record at your DNS provider:
  game.example.com.  A  203.0.113.10
```

Create that A record. Let's Encrypt validates over HTTP on port 80, so the record has to resolve to the Elastic IP before Traefik can get a certificate.

## Connecting

```bash
task aws:connect
```

It:

1. fetches the kubeconfig from `/towerfall/prod/kubeconfig` into `.aws-kubeconfig` at the repository root (gitignored, owner-only where the file system supports it), and renames its context to `towerfall-prod`;
2. opens the SSM tunnel to the node's `127.0.0.1:6443` in the foreground, on a free local port, and points `.aws-kubeconfig` at that port;
3. prints the kubectl prefix to use.

Leave it running and use kubectl from another terminal, at the repository root:

```bash
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod get nodes
```

Always pass both flags. The tasks never write `~/.kube/config` or change kubectl's current context. Ctrl-C ends the tunnel and frees the local port. The kubeconfig holds cluster-admin credentials; the tasks never print it.

Other tasks:

```bash
task aws:status          # node state, Elastic IP, and SSM ping status
task aws:shell           # interactive shell on the node, with your own AWS credentials
task aws:logs            # last 100 lines of the k3s journal and the cloud-init log (TAIL=... for more)
```

## Debugging

### Pods

With `aws:connect` running:

```bash
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod get pods -A
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod -n towerfall describe pod <pod>
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod -n towerfall logs deploy/backend
```

The node has 2 GiB of memory. Pods stuck in `Pending` with an `Insufficient memory` event mean the workloads do not fit; `kubectl ... top pods -A` shows usage (k3s ships metrics-server).

### Traefik and certificates

Traefik runs in `kube-system`. A Let's Encrypt resolver named `le` stores its account and certificates in `/data/acme.json` on a persistent local-path volume, so certificates survive restarts and no new order is placed when the pod or node comes back.

```bash
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod -n kube-system get pods,pvc -l app.kubernetes.io/name=traefik
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod -n kube-system logs deploy/traefik
```

- Before anything is deployed, `curl -k https://<elastic-ip>/` returns Traefik's `404 page not found` with its self-signed default certificate, and `curl -I http://<elastic-ip>/` returns a redirect to HTTPS.
- Traefik orders a certificate only for a router that asks for the `le` resolver, such as the game's Ingress (#141). Its log shows `acme` errors when an order fails.
- Most failed orders mean the A record does not resolve to the Elastic IP yet, or port 80 is not reachable. Check `nslookup <PROD_HOST>` and `curl -I http://<PROD_HOST>/`.
- Let's Encrypt rate-limits repeated failures and duplicate certificates for the same name. Fix the cause before retrying, and don't delete the `traefik` PVC: that discards the stored certificate and forces a new order.

### The node

- `task aws:status` shows whether the instance is running and whether its SSM agent is online.
- `task aws:logs` shows the k3s journal and `/var/log/cloud-init-output.log`, where the user data's output (the k3s install) lands. A failed install is not retried by re-running setup; terminate the node, or destroy the stack, and set up again.
- `task aws:shell` opens a root-capable shell on the node. Useful commands there: `sudo systemctl status k3s`, `sudo journalctl -u towerfall-publish-kubeconfig`, `sudo k3s kubectl get pods -A`.
- If SSM never comes online, the node's boot log is still available: `aws ec2 get-console-output --instance-id <id> --latest --output text`.
- If `towerfall-publish-kubeconfig` fails because the kubeconfig grew past 4096 bytes, the standard-tier parameter limit, its journal says so.

### Reboots and maintenance

After a reboot, or a stop and start (such as an AWS maintenance event), the node comes back with no manual step:

- The Elastic IP stays associated, so DNS does not change.
- k3s starts at boot, and `towerfall-publish-kubeconfig` refreshes the stored kubeconfig after it does.
- Traefik reloads its certificate from its volume.
- Run `task aws:connect` again; it fetches the kubeconfig fresh.

The game keeps its state in memory, so any restart ends the games in progress.

There are no automatic OS updates. To patch the node, destroy and set up the stack again (then redeploy), or run `sudo dnf upgrade --releasever=latest` from `aws:shell` and reboot.

## Certificate rotation

k3s issues its own client and server certificates for one year. It renews those close to expiry when it starts. A node that never restarts for a year ends up with an expired kubeconfig, which breaks `aws:connect` and deploys until k3s restarts.

Restart k3s once a year, for example from `task aws:shell`:

```bash
sudo systemctl restart k3s
```

The publish unit then stores the renewed kubeconfig. Rebooting the node does the same.

## Cost

Approximate On-Demand prices in `us-east-1`; other regions differ a little.

- EC2 `t4g.small`: about $12.30 a month.
- Public IPv4 address (the Elastic IP): about $3.65 a month.
- EBS gp3 root volume, 20 GiB: about $1.60 a month.
- Data transfer out: the first 100 GB a month across the account is free, then about $0.09 per GB.
- SSM Session Manager, the standard-tier parameter, and the `aws/ssm` KMS key: free.
- VPC, subnet, internet gateway, route table, and security group: free.
- AWS Budget: free (the first two budgets in an account are free).

That is about $18 a month in total.

## Teardown

```bash
task aws:cluster-destroy               # lists what it would delete, deletes nothing, and fails
task aws:cluster-destroy CONFIRM=prod  # deletes it
```

Both need what setup needs: the AWS CLI logged in to the account, and `gh` logged in with admin rights on the repository. Destroy checks `gh auth status` before it lists anything, because it deletes the `prod` environment.

With `CONFIRM=prod`, destroy:

1. terminates the node and waits for it;
2. releases the Elastic IP;
3. deletes the security group, subnet, route table, internet gateway, and VPC;
4. deletes the node role and instance profile, the deploy role, the kubeconfig parameter, and the budget;
5. deletes the GitHub `prod` environment.

It keeps the account's OIDC provider for GitHub, which other projects may use, and says so. Each step skips what is already gone, so destroy also cleans up after an interrupted setup and can be run twice. Remove the DNS record at your provider yourself.
