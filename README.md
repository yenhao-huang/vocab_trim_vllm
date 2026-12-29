# vocab_trim

At each decoding step, the output layer (`lm_head`) reads one row of weights per token in the vocabulary. On GPUs such as the NVIDIA L40 and GB10, memory bandwidth can limit how quickly the layer reads these weights.

This vLLM plugin computes logits for a subset of the vocabulary. The output layer reads fewer weights and performs fewer calculations per step.

## Demo

Qwen4 MTP with vocabulary trimming on both the target and draft heads.

https://github.com/user-attachments/assets/deeee69b-67ac-4833-ae27-7070678679d4

## Performance

Both benchmarks ran on NVIDIA GB10. Gemma4 measures decode throughput. Qwen4 measures end-to-end throughput with both the target and MTP draft trimmed.

| Model | Output rows per head | Baseline | Vocab Trim | Throughput gain |
|---|---:|---:|---:|---:|
| Gemma-4-26B-A4B | 262,144 → 98,514 | 33.19 tok/s | 41.06 tok/s | **+23.7%** |
| Qwen4-35B-A3B-NVFP4 (MTP) | 248,320 → 111,722 | 52.44 tok/s | 56.50 tok/s | **+7.7%** |

The Qwen4 benchmark used four prompts, each repeated three times, with one request at a time and 256 output tokens per request. The two benchmarks measure different stages of generation, so their gains are not directly comparable.

[Gemma4 benchmark](docs/perf.md) · [Gemma4 video](docs/baseline_vs_plugin.mp4) · [Qwen4 benchmark and GPU profile](docs/perf_qwen4.md)

## Requirements

Use tensor parallel size 1 and an unquantized `lm_head`. Check the [output limitations](#limitations) before trimming the target vocabulary.

## GHCR image for vLLM v0.35.0

The Linux amd64 image includes the plugin and four subset files under `/plugin/data`. It uses the upstream `vllm serve` entrypoint. Mount your model as usual. To enable Gemma4 trimming in an existing Compose service, use:

```yaml
services:
  vllm-service:
    image: ghcr.io/yenhao-huang/vocab-trim-vllm:v0.35.0
    environment:
      LMHEAD_VOCAB_SUBSET_PATH: /plugin/data/zh_en_99.npy
```

For Qwen4 MTP, replace the Gemma4 variable with `QWEN4_MTP_SUBSET_PATH` (draft only) or `QWEN4_SUBSET_PATH` (target and draft) and set its value to `/plugin/data/qwen4_mtp.npy`. Leave all three unset for baseline output. See [configuration](#configuration) and [limitations](#limitations) before enabling a mode.

```bash
docker pull ghcr.io/yenhao-huang/vocab-trim-vllm:v0.35.0
```

Private packages require a GitHub account with package access and a GHCR login. See [publishing and verification](docs/ghcr.md) for the build and test commands.

## How to use

This example adds Vocab Trim to an existing Gemma4 service. It assumes the service is named `vllm-service` and uses `vllm/vllm-openai:v0.32.0`. Substitute your service name and use the same base image as your working deployment.

### 0. Prepare the Docker build context

From the repository root, create a file named `Dockerfile` alongside [`pyproject.toml`](pyproject.toml), [`src/`](src/) and [`data/`](data/).

```dockerfile
FROM vllm/vllm-openai:v0.32.0

COPY pyproject.toml /opt/vocab_trim/
COPY src/ /opt/vocab_trim/src/
COPY data/ /opt/vocab_trim/data/

ENV LMHEAD_VOCAB_SUBSET_PATH=/opt/vocab_trim/data/zh_en_99.npy

RUN test -s "$LMHEAD_VOCAB_SUBSET_PATH" \
    && python3 -m pip install --no-deps --no-build-isolation /opt/vocab_trim \
    && python3 -c "import vocab_trim"
```

Check that the package metadata, plugin and Gemma4 subset are present. If Docker reports a missing file, check the current directory and any `.dockerignore` rules.

```bash
ls Dockerfile pyproject.toml src/plugin/__init__.py data/zh_en_99.npy
```

### 1. Build the image

Run this on the Docker host that runs your Compose service. The final `.` uses the repository root as the build context.

```bash
docker build -t vllm-vocab-trim:0.32.0 .
```

### 2. Update Docker Compose

The image enables Gemma4 trimming with `zh_en_99.npy` by default. In your existing Compose file, change the service image and remove any old `LMHEAD_VOCAB_SUBSET_PATH` override to use the image default. Keep your other environment variables, model mounts, GPU settings, ports and server arguments. The image includes the plugin and subset files and inherits the vLLM entrypoint.

```yaml
services:
  vllm-service:
    image: vllm-vocab-trim:0.32.0
```

The bundled Compose files below use a separate startup script to install the plugin from a bind mount. Use them as standalone alternatives to this workflow.

### 3. Start the service and verify the plugin

Run these commands in the directory containing your Compose file. For a custom filename, include `-f <filename>` after `docker compose` in each command. Recreating the service interrupts active requests.

```bash
docker compose config -q
docker compose up -d --force-recreate vllm-service
docker compose logs -f vllm-service | grep 'vocab subset active'
```

For Gemma-4-26B-A4B with `zh_en_99.npy`, look for `vocab subset active: lm_head 262144 -> 98514 rows`.

**Baseline.** Set `LMHEAD_VOCAB_SUBSET_PATH: ""` under the service's `environment` mapping and recreate the service. Removing this override restores the image default on the next recreation.

**Missing subset file.** If startup reports `FileNotFoundError`, check the image first, then check the service with its Compose environment and mounts applied. Both commands should print the same nonempty file unless you intentionally changed the subset.

```bash
docker run --rm --entrypoint sh vllm-vocab-trim:0.32.0 -c 'ls -lh "$LMHEAD_VOCAB_SUBSET_PATH"'
docker compose run --rm --no-deps --entrypoint sh vllm-service -c 'ls -lh "$LMHEAD_VOCAB_SUBSET_PATH"'
```

If the image check fails, verify the build context in step 0 and rebuild. If only the service check fails, check the selected image, environment overrides and any mounts covering `/opt/vocab_trim` or its data directory.

## Configuration

Give only one variable a nonempty value. Empty values count as unset. For a Qwen4 image, omit the Gemma4 `ENV` line from the Dockerfile or override it with an empty string before enabling a Qwen4 mode. See the [mode implementations](src/plugin/modes/).

| Mode | Variable | Trimmed heads | Output |
|---|---|---|---|
| `qwen4_target_mtp` | `QWEN4_SUBSET_PATH` | Target model and MTP draft | Only tokens in the subset |
| `qwen4_mtp` | `QWEN4_MTP_SUBSET_PATH` | MTP draft only | Full vocabulary: drafts are verified by the full target head |
| `gemma4` | `LMHEAD_VOCAB_SUBSET_PATH` | Gemma4 | Only tokens in the subset |

Run the following examples from the repository root. They use the original vLLM images or a local vLLM installation.

### Qwen4-35B-A3B-NVFP4

Install the plugin in a vLLM environment that supports `Qwen4ExpForCausalLM` and `Qwen4ExpMTP`. Then start your server with your usual MTP command in the same shell.

```bash
python3 -m pip install --no-deps --no-build-isolation .
export QWEN4_SUBSET_PATH="$PWD/data/qwen4_mtp.npy"
```

Look for `vocab subset active: lm_head 248320 -> 111722 rows` in the startup logs, once for `Qwen4ExpForCausalLM` and once for `Qwen4ExpMTP`.

Or use the [Qwen4 Compose file](compose.qwen4.yaml), which mounts the plugin and sets the subset path. Stop your existing Qwen4 container first, because both use port 12346.

```bash
docker compose -f compose.qwen4.yaml up -d
docker compose -f compose.qwen4.yaml logs qwen4 | grep 'vocab subset active'
```

By default the Compose file trims both heads. Run `SUBSET= MTP_SUBSET=/plugin/data/qwen4_mtp.npy docker compose -f compose.qwen4.yaml up -d` to trim only the MTP draft, or `SUBSET= docker compose -f compose.qwen4.yaml up -d` for the baseline.

### Gemma-4-26B-A4B

The [Compose file](compose.gemma4.yaml) uses vLLM v0.32.0 and `data/zh_en_99.npy`. Set `MODEL_DIR` to the model directory on your Docker host.

```bash
export MODEL_DIR=/path/to/gemma-4-26b-a4b-it
docker compose -f compose.gemma4.yaml up -d
docker compose -f compose.gemma4.yaml logs gemma | grep 'vocab subset active'
```

Run `SUBSET= docker compose -f compose.gemma4.yaml up -d` for the baseline. See the [Docker setup guide](docs/add_plugin.md) for more options.

## Methodology

1. **Rank tokens.** [trim_vocab.py](src/tools/trim_vocab.py) counts tokens in English mC4 using each model’s tokenizer. It selects the most frequent tokens until they cover 99% of occurrences.
2. **Build the vocabulary.** Keep ASCII tokens from that selection, then add Han characters, punctuation, byte tokens, special tokens, and chat template tokens. Save each model’s token IDs in a separate `.npy` file.
3. **Select output weights.** The [plugin](src/plugin/__init__.py) copies the corresponding rows from `lm_head`. **Qwen4** with `QWEN4_SUBSET_PATH` and **Gemma4** can only generate tokens in the subset. **Qwen4** with `QWEN4_MTP_SUBSET_PATH` uses the subset for MTP drafts only and verifies them against the full vocabulary.

<details>
<summary>Rebuild the subset with your Qwen4 tokenizer</summary>

```bash
bash src/tools/download_mc4_validation.sh data/raw/mc4_validation en:128
python3 src/tools/trim_vocab.py --tokenizer /Qwen4/tokenizer-compat/tokenizer.json \
    --data data/raw/mc4_validation/en --coverage 0.99 \
    --extra-filter ascii --out data/qwen4_mtp
```

</details>

## Limitations

Trimming the target vocabulary can change wording and restrict multilingual output. The subset excludes some low-frequency English tokens, accented characters, emoji and tokens containing Japanese, Korean or Arabic. For Qwen4, choose draft-only mode to keep the full output vocabulary.

Output text differed in all 12 Qwen4 request pairs and in one of three Gemma4 examples. We did not systematically evaluate answer quality.
