# Publishing Vocab Trim for vLLM v0.35.0

The [GHCR workflow](../.github/workflows/ghcr.yml) publishes Linux amd64 images. It runs on pushes to the `release/v0.35.0` branch or the `v0.35.0` tag. Once the workflow is on the default branch, maintainers can also run it from Actions. Use a trusted ref. Each run that passes the image checks publishes a `sha-<full-commit>` tag, updates `v0.35.0`, and records a pull command with the image digest in the job summary. Pin the digest in production to keep the same build.

The workflow uses the repository's `GITHUB_TOKEN`. The source label in [Dockerfile.ghcr](../Dockerfile.ghcr) associates the package with the repository. If the package already exists, ensure the repository has write access under **Package settings → Manage Actions access**. A new personal package defaults to private. Keep this setting until publication is intended.

## Local validation

From the repository root, run the following on an amd64 Docker host with room for the upstream vLLM image.

```bash
docker build --network=none -f Dockerfile.ghcr -t vocab-trim-vllm:check-ghcr .
bash scripts/check-image.sh vocab-trim-vllm:check-ghcr
```

Docker fetches the pinned base if missing. Installation runs offline. The checks exercise plugin discovery in fresh processes and compare subset logits on CPU. They do not load model weights or measure GPU inference.

## Using a private package

Sign in with a personal access token (classic) with `read:packages` at the password prompt. Use the username of the account granted access.

```bash
docker login ghcr.io --username YOUR_GITHUB_LOGIN
docker pull ghcr.io/yenhao-huang/vocab-trim-vllm:v0.35.0
```

The image contains the plugin and subset files. Model weights are supplied separately. See [the Compose example](../README.md#ghcr-image-for-vllm-v0350).
