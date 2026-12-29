# Publishing Vocab Trim to GHCR

The [package](https://github.com/yenhao-huang/vocab_trim_vllm/pkgs/container/vocab-trim-vllm) contains Linux amd64 images. See [supported versions](../README.md#features) and [local builds](vdi/README.md).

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
