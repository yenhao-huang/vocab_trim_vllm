# Build a Vocab Trim Docker image

Use the [prebuilt GHCR image](../../README.md#how-to-use) if a published tag matches your deployment. To build locally, run the commands below from the repository root on the Docker host that runs your service.

## Build with the release Dockerfile

[Dockerfile.ghcr](../../Dockerfile.ghcr) pins each official vLLM base by digest. On a Linux amd64 host, select `v0.35.0`, `v0.32.0` or `v0.22.0` using `VLLM_VERSION`. The build installs the plugin, copies the four vocabulary subsets into `/plugin/data` and keeps the upstream entrypoint. Model weights stay outside the image.

```bash
ls Dockerfile.ghcr pyproject.toml src/plugin/__init__.py data/zh_en_99.npy data/qwen4_mtp.npy
VLLM_VERSION=v0.32.0
IMAGE="vocab-trim-vllm:local-$VLLM_VERSION"
docker build --network=none -f Dockerfile.ghcr \
  --build-arg "VLLM_VERSION=$VLLM_VERSION" -t "$IMAGE" .
bash scripts/check-image.sh "$IMAGE" "$VLLM_VERSION"
```

The final `.` supplies the repository as the build context. Docker can fetch a missing base image. The installation step runs offline. The [image checks](../../scripts/check-image.sh) verify the pinned vLLM version, plugin registration, subset files and CPU logits without loading a model. For `v0.22.0`, the checks verify Gemma4 and confirm that both unsupported Qwen4 modes report an error.

## Build with another vLLM base

Use this option if your deployment requires a specific vLLM or CUDA build. Start from the image that already serves your model. The example starts with the standard vLLM v0.32.0 image for Gemma4. Substitute your own compatible base with Python, pip and setuptools.

Create `Dockerfile.local` at the repository root with the following contents.

```dockerfile
ARG BASE_IMAGE=vllm/vllm-openai:v0.32.0
FROM ${BASE_IMAGE}

RUN --mount=type=bind,target=/src,readwrite \
    python3 -m pip install --no-index --no-cache-dir --no-deps --no-build-isolation /src
COPY data/*.npy /plugin/data/
```

Use the same [build context filters](../../Dockerfile.ghcr.dockerignore) as the release image. Replace the base and local tag together when changing versions.

```bash
cp Dockerfile.ghcr.dockerignore Dockerfile.local.dockerignore
docker build --network=none -f Dockerfile.local \
  --build-arg BASE_IMAGE=vllm/vllm-openai:v0.32.0 \
  -t vocab-trim-vllm:custom-gemma4 .
```

Check that vLLM can load the plugin for your model. This example checks Gemma4 without loading weights.

```bash
docker run --rm --network=none --entrypoint python3 \
  -e LMHEAD_VOCAB_SUBSET_PATH=/plugin/data/zh_en_99.npy \
  vocab-trim-vllm:custom-gemma4 -c '
from vllm.plugins import load_general_plugins
from vocab_trim import select_mode
from vocab_trim.core import compute_logits_subset

load_general_plugins()
model = select_mode().model_classes()[0]
assert model.compute_logits is compute_logits_subset
print(model.__name__, len(model.vocab_subset_keep_ids))
'
```

Expect `Gemma4ForCausalLM 98514`. If you choose the separate `v0.32.0-cu129` variant and encounter a missing `libnvrtc.so.13` error while loading TorchCodec, check the CUDA libraries in your deployment. The [Gemma4 Compose example](../../compose.gemma4.yaml) uses a host-specific `COMPAT_DIR` mount. Use the standard base above if you do not have those libraries.

## Use the local image

Follow [Update Docker Compose](../../README.md#2-update-docker-compose) with your local image tag in the `image` field. For a local-only build, set `pull_policy: never`. Select one [subset variable](../../README.md#configuration) and verify the startup logs with your actual model.

To enable Gemma4 by default in a **custom** image, append the following lines to `Dockerfile.local` before building.

```dockerfile
ENV LMHEAD_VOCAB_SUBSET_PATH=/plugin/data/zh_en_99.npy
RUN test -s "$LMHEAD_VOCAB_SUBSET_PATH"
```

For this custom default, set `LMHEAD_VOCAB_SUBSET_PATH: ""` in Compose to disable trimming or to use a Qwen4 mode. Removing the override restores the image default.

If the service reports a missing subset, compare the files in the image with those visible through Compose. Substitute your image tag and service name.

```bash
docker run --rm --entrypoint sh vocab-trim-vllm:local-v0.32.0 -c 'ls -lh /plugin/data'
docker compose run --rm --no-deps --entrypoint sh vllm-service -c 'ls -lh /plugin/data'
```

If the image lacks the files, check the build context and ignore rules. If only the Compose service lacks them, check mounts covering `/plugin` or `/plugin/data`.

For release tags, permissions and automation, see [Publishing to GHCR](../ghcr.md).
