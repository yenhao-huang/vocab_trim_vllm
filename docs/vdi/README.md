# Build Vocab Trim for Gemma 4

Run this command from the repository root.

```bash
docker build -f docs/vdi/Dockerfile -t vllm-vocab-trim:0.32.0 .
```

The [Dockerfile](Dockerfile) adds Vocab Trim to `vllm/vllm-openai:v0.32.0-cu129` and keeps the `vllm serve` entrypoint. It enables the Gemma 4 `zh_en_99.npy` vocabulary by default.

In your existing Compose service, set the image to the local tag.

```yaml
image: vllm-vocab-trim:0.32.0
```
