# Publishing Vocab Trim to GHCR

The [package](https://github.com/yenhao-huang/vocab_trim_vllm/pkgs/container/vocab-trim-vllm) contains Linux amd64 images. See [supported tags](../README.md#ghcr-images) and [local builds](vdi/README.md).

## Add a vLLM version

1. Add a stage in [Dockerfile.ghcr](../Dockerfile.ghcr) before `FROM ${VLLM_VERSION}`. Pin the official image by digest and name the stage after the tag, including the leading `v`.
2. Add the tag to [ghcr.yml](../.github/workflows/ghcr.yml) in three places — `push.tags`, `workflow_dispatch.inputs.version.options` and the `for version in` loop in the plan job.
3. [Build and test the image](vdi/README.md#build-with-the-release-dockerfile) with the new `VLLM_VERSION`. If the release changes model support, update the [plugin](../src/plugin/) and [image checks](../src/tests/check_image.py) together.
4. After publishing, verify the tag on GHCR and add the tested modes to the [README compatibility table](../README.md#ghcr-images). Update the version list in the [build guide](vdi/README.md).

## Choose a release

The [workflow](../.github/workflows/ghcr.yml) selects versions according to the trigger.

| Trigger | Result |
|---|---|
| Push to a `release/**` branch | Publish missing version tags. Keep existing public tags unchanged. Markdown-only pushes are ignored. |
| Push a Git tag named `v0.22.0`, `v0.32.0` or `v0.35.0` | Publish that version, updating its image tag if it already exists. |
| **Actions → Publish Vocab Trim to GHCR → Run workflow** | Select a trusted ref and one version to publish. Manual runs are available once the workflow is on the default branch. |

Each job builds the selected base, checks the plugin and CPU logits, then pushes the version and a build tag of the form `<version>-sha-<full-commit>`. The workflow compares the two manifest digests and writes a pinned pull command to the job summary. Use that digest to deploy a specific build. The original `v0.35.0` release also has a legacy `sha-<full-commit>` tag.

## Access

Public images allow anonymous pulls. The workflow publishes with the repository's `GITHUB_TOKEN`. The source label in [Dockerfile.ghcr](../Dockerfile.ghcr) associates the package with the repository. If publishing fails with a permission error, check the repository's write access under **Package settings → Manage Actions access**.
