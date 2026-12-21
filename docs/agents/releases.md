# Releases

Read before starting, verifying or recovering a release, or changing `release.yml` or `release-images.yml`.

## The release workflow

- `release.yml` runs only on manual dispatch from `main`, never on a push. Its required `version` input is `X.Y.Z` or `X.Y.Z-<pre>` (e.g. `0.1.0-rc1`, published as a GitHub pre-release); a malformed version, a run off `main`, or a version whose `vX.Y.Z` tag exists stops the run before anything is built.
- The run then calls `backend.yml`, `bot2.yml`, `frontend.yml`, `frontend-e2e.yml`, and `integration.yml` on the commit it pinned, and builds images only if all five succeed, so a failing test, a dependency audit finding, or a Grype finding stops a release before any image is pushed or tag created.
- Start one with `gh workflow run release.yml --ref main -f version=X.Y.Z`.
- A release builds `backend`, `frontend`, and `bot2` (the Bot Service) for `linux/amd64` only from the head of `main`, pushes them to GHCR, signs each digest with cosign (keyless), and attests its build provenance and SPDX SBOM.
- That happens in `release-images.yml`, a reusable workflow that only `release.yml` calls (its jobs run only in this repository) and that the image signatures and attestations name as their signer (SLSA Build L3): its `build` job has no `id-token`, and its `attest` job, which signs, runs no repository code.
- `publish` then attests `digests.json` and the SBOMs, pushes a `vX.Y.Z` tag signed with gitsign (keyless), creates the GitHub Release on it (notes generated from the merged PR titles) with the SBOMs, `digests.json`, and their attestation bundle `release-assets.sigstore.json`, and tags each image `X.Y.Z`.
- Releases up to v0.2.0 were signed by `release.yml` and have no tag signature or asset attestation. Releases before `bot2` was released have only `backend` and `frontend`.
- Releasing never deploys: deployments are managed in a private infrastructure repository, which pins a release's digests.
- A release whose `publish` job failed is recovered with "Re-run failed jobs" within 7 days (the retention of the image digests and SBOMs); "Re-run all jobs" stops in `plan` once the tag exists.

## Verifying a release

- `task release:verify VERSION=X.Y.Z` - Check a release (pre-release versions such as `0.1.0-rc1` too): its `backend` and `frontend` images, and its `bot2` image when its `digests.json` names one (releases before `bot2` was released have none, which it says): for each digest, the cosign signature and the provenance and SBOM attestations, from `release-images.yml` on `main` (`release.yml` for v0.2.0 and earlier, a fixed list in the task) at the commit the tag names; for releases after v0.2.0, also the tag's gitsign signature and its tag name, and the attestation of `digests.json` and each SBOM, matched by name, all from `release.yml` on `main` (needs `gh`, cosign v3, and `jq`, plus `git` and gitsign 0.16.0 or later for those releases)
