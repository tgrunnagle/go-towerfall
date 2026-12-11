# AWS prod cluster

Production runs on one EC2 instance in AWS, at the lowest running cost that still serves HTTPS:

- **The node**: one On-Demand `t4g.small` (arm64, 2 GiB) running [k3s](https://k3s.io). It runs the Kubernetes control plane and every workload.
- **Ingress**: k3s's bundled Traefik. It listens on ports 80 and 443 of the node's Elastic IP, gets certificates from Let's Encrypt (HTTP-01), and redirects HTTP to HTTPS.
- **Access**: no SSH, and no public Kubernetes API. The security group admits only TCP 80 and 443. Operators and CI reach the Kubernetes API through an SSM port-forwarding session to the node's `127.0.0.1:6443`.
- **DNS**: one A record at your own DNS provider points the prod hostname at the Elastic IP. There is no Route 53.

The **prod stack** is every AWS resource tagged `towerfall:stack=prod`. The `aws:*` tasks find resources by that tag (IAM roles, the SSM parameter, and the budget by their fixed names), not by a local state file, so any checkout can inspect or destroy the stack. Unlike the per-checkout kind and compose deployments, the prod stack is one fixed, shared stack.

The tasks cost money or delete things. Coding agents run them only when the user asks.

This page covers the cluster and deploying the game onto it (see Deploying).

## Prerequisites

- [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html), logged in to the account (`aws sso login --profile <profile>`, then `aws sts get-caller-identity --profile <profile>` works).
- The [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html) for the AWS CLI, for `aws:connect` and `aws:shell`.
- [kubectl](https://kubernetes.io/docs/tasks/tools/), within one minor version of the cluster's k3s (v1.33, so v1.32 to v1.34).
- [Task](https://taskfile.dev).
- [GitHub CLI](https://cli.github.com) (`gh`), logged in with admin rights on the repository. Setup creates the `prod` environment, its secrets, and its variable.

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

Setup is idempotent. Each step looks its resource up and creates it only if it is missing, and prints `created` or `exists` for each one. A run that fails or is interrupted with Ctrl-C resumes where it stopped when run again. A run on a complete stack creates nothing, and brings the deploy role's policies, the GitHub environment, and (with `BUDGET_EMAIL` set) the budget's limit and alert recipients back to what setup defines.

The exception is a failed k3s install. The node's user data runs only on its first boot, so a re-run does not retry it: setup times out waiting for the kubeconfig, and `task aws:logs` shows the failure. Terminate the node (or run `task aws:cluster-destroy CONFIRM=prod`) and run setup again.

It creates:

- A VPC (`10.40.0.0/16`) with one public subnet, an internet gateway, and a route table.
- A security group with inbound TCP 80 and 443 from anywhere, and nothing else.
- The node role and instance profile `towerfall-prod-node`: `AmazonSSMManagedInstanceCore`, plus `ssm:PutParameter` on `/towerfall/prod/kubeconfig` only.
- The node: the latest Amazon Linux 2023 AMI, IMDSv2 required with a hop limit of 1 (so pods cannot reach the node role's credentials), an encrypted 20 GiB gp3 root volume, and termination protection off so destroy works.
- An Elastic IP associated with the node.
- Deploy access for GitHub Actions:
  - the account's IAM OIDC provider for `token.actions.githubusercontent.com`, reused if it already exists;
  - the role `towerfall-prod-deploy`, which only a workflow job in this repository's `prod` environment can assume (`StringEquals` on `aud` = `sts.amazonaws.com` and `sub` = `repo:tgrunnagle/go-towerfall:environment:prod`). It can describe instances, start port-forwarding sessions (and no other session document) to instances tagged `towerfall:stack=prod`, end its own sessions, and read the kubeconfig parameter. The port-forwarding document accepts any port, so the role can reach any port the node listens on, not only the Kubernetes API on 6443. That grants nothing beyond the cluster-admin kubeconfig it can already read.
- The GitHub environment `prod`, deployable from `main` only, with the secrets `AWS_ROLE_ARN` and `PROD_HOST` and the variable `AWS_REGION`. The role ARN (which holds the account ID) and the host are secrets because GitHub masks secrets everywhere in the public `deploy.yml` log, and prints variables in plain text. A setup run also deletes variables of those two names left by an earlier setup.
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

## Deploying

### Deploying a release

```bash
task aws:deploy VERSION=1.2.3
```

It dispatches [`deploy.yml`](../.github/workflows/deploy.yml) on `main` with that version, prints the run's URL, and watches the run until it ends; the task fails when the run fails. It needs `gh`, logged in with write access to the repository, and no AWS credentials: the workflow assumes the deploy role itself. The same dispatch from the Actions tab, or `gh workflow run deploy.yml --ref main -f version=1.2.3`, does the same.

The run:

1. downloads `digests.json` from release `v1.2.3`, and stops if the release or the file is missing;
2. verifies each digest's cosign signature and its build provenance and SBOM attestations, all from `release.yml` on `refs/heads/main` (what `task release:verify` checks), and stops on any failure before making an AWS call;
3. assumes `towerfall-prod-deploy`, which trusts only the `prod` environment, which deploys from `main` only;
4. finds the node by its tag, fetches the kubeconfig to an owner-only file that no step prints, and opens an SSM tunnel to the Kubernetes API;
5. runs `k8s/install.sh --apply` in ingress mode: `K8S_TUNNEL=false`, `K8S_BOT2=false`, `K8S_INGRESS_HOST=$PROD_HOST`, and `BACKEND_IMAGE` and `FRONTEND_IMAGE` set to the release's digests;
6. waits up to 5 minutes each for the `backend` and `frontend` rollouts;
7. checks that `https://<PROD_HOST>/` and `https://<PROD_HOST>/api/maps` return 200, retrying for up to 3 minutes;
8. writes the version and digests to the job summary, and always closes the tunnel and deletes the kubeconfig.

Prod then runs the Deployments `backend` and `frontend` and the Ingress `towerfall` for `PROD_HOST`, in the namespace `towerfall`. The bot service is not deployed: its only image is the CUDA training image, too large for the node, so adding a bot to a prod game returns the backend's bot-service error.

Deploys run one at a time, and a running deploy is never cancelled. A deploy started while another runs waits for it. GitHub keeps at most one waiting deploy, so a third dispatch replaces (cancels) the second if that one is still waiting; the latest dispatch is the one that runs. A deploy that changes the backend image restarts the backend, which ends the games in progress. Redeploying the running version leaves the backend alone and restarts only the frontend.

The run's log is public, like the repository. GitHub masks the `AWS_ROLE_ARN` and `PROD_HOST` secrets in it, the workflow masks the node's instance ID, and the AWS credentials action masks the account ID. A `prod` environment made by an earlier setup, which stored those two as variables, fails the first step until `task aws:cluster-setup` runs again.

### Why publishing a release does not deploy

Deploying is a separate, deliberate step. Publishing a release (`release.yml`) builds, signs, and tags images and never changes prod, and `deploy.yml` has no trigger but a manual dispatch. A `release: published` trigger would not work anyway: GitHub does not start workflows from events created with the `GITHUB_TOKEN`, which is what `release.yml` publishes with.

### The first deploy and certificate issuance

On the first deploy, Traefik sees the new Ingress ask for the `le` resolver and orders a certificate from Let's Encrypt over HTTP-01. That needs the A record from setup to resolve to the Elastic IP already. Issuance usually takes well under a minute, and the smoke test's 3 minutes of retries cover it.

If the A record has not propagated yet, the smoke test fails after 3 minutes even though the pods are running. Check `nslookup <PROD_HOST>`, wait for it to return the Elastic IP, and run `task aws:deploy` again with the same version. Don't re-run it in a loop: Let's Encrypt rate-limits repeated failed orders (see Traefik and certificates, below).

### Rolling back

Rollback is a deploy of an earlier release:

```bash
task aws:deploy VERSION=1.2.2
```

It verifies and deploys that release's digests the same way.

Only the images roll back. The workflow runs on `main`, so it renders and applies the manifests in `k8s/` as they are on `main`, with the older release's images. When a release changed the manifests together with the images (the nginx config, environment variables, probe paths), rolling back past it pairs the older images with the newer manifests. Check `git log v1.2.2..main -- k8s/` before rolling back across such a change.

### When a deploy fails

Open the run (the task prints its URL; `gh run list --workflow deploy.yml` lists them) and find the first failed step:

- **Download digests.json**: the version is malformed, or has no release or no `digests.json`. Nothing was changed.
- **Verify signatures and attestations**: a digest does not carry a signature or attestation from `release.yml` on `main`. Nothing was changed and no AWS call was made. `task release:verify VERSION=...` shows the same checks locally.
- **configure-aws-credentials**: the role could not be assumed. Run `task aws:cluster-setup` again to restore the role and the environment's secrets and variable, and make sure the run is on `main`; the `prod` environment refuses other branches.
- **Open the SSM tunnel**: the node is not running, or its SSM agent is not online. `task aws:status` shows which.
- **Apply the manifests**: `kubectl apply` failed; its error is in the log.
- **Wait for the rollouts**: new pods did not become Ready within 5 minutes. Neither Deployment removes an old pod before a new one is Ready, so the previous version keeps serving. The step lists the pods.
- **Smoke test**: the pods are Ready, but the host did not answer 200 over HTTPS. On a first deploy, see above. Otherwise check the Ingress and Traefik's log.

To debug a rollout, run `task aws:connect` and, from another terminal:

```bash
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod -n towerfall get deploy,pods,ingress
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod -n towerfall describe pod <pod>
kubectl --kubeconfig .aws-kubeconfig --context towerfall-prod -n towerfall rollout history deployment/backend
```

A pod in `ImagePullBackOff` names the image it cannot pull. A stuck rollout stays stuck until the next deploy: deploying the version that last succeeded (or a fixed one) replaces it.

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
- Traefik orders a certificate only for a router that asks for the `le` resolver, such as the game's Ingress. Its log shows `acme` errors when an order fails.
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
