# vocab_trim

At each decoding step, the output layer (`lm_head`) reads one row of weights per token in the vocabulary. On GPUs such as the NVIDIA L40 and GB10, memory bandwidth can limit how quickly the layer reads these weights.

This vLLM plugin computes logits for a subset of the vocabulary. The output layer reads fewer weights and performs fewer calculations per step.

### Qwen4 MTP: Target + Draft

https://github.com/user-attachments/assets/deeee69b-67ac-4833-ae27-7070678679d4

For the 512-token request shown above, throughput was 47.5 tok/s without the plugin and 58.8 tok/s with it (23.8% higher). In the [12-request benchmark](#results), each request generated 256 tokens. Average throughput was 7.7% higher with the plugin.

## Requirements

If you trim the target head, make sure your application can tolerate a restricted output vocabulary. The subset excludes some low-frequency English tokens, accented characters, emoji, and tokens containing Japanese, Korean, Arabic, or a mix of Chinese and English. For Qwen4, use draft-only mode to preserve the full output vocabulary.

## How to use

This example adds Vocab Trim to an existing Gemma4 service. It assumes the service is named `vllm-service` and uses `vllm/vllm-openai:v0.32.0`. Substitute your service name and use the same base image as your working deployment. The plugin requires tensor parallel size 1 and an unquantized `lm_head`.

### 0. Prepare the Docker build context

From the repository root, create a file named `Dockerfile` alongside [`pyproject.toml`](pyproject.toml), [`src/`](src/) and [`data/`](data/).

```dockerfile
FROM vllm/vllm-openai:v0.32.0

COPY pyproject.toml /opt/vocab_trim/
COPY src/ /opt/vocab_trim/src/
COPY data/ /opt/vocab_trim/data/

RUN python3 -m pip install --no-deps --no-build-isolation /opt/vocab_trim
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

In your existing Compose file, replace the service's `image` and add the subset path to its `environment` mapping. Keep your other environment variables, model mounts, GPU settings, ports and server arguments. The image includes the plugin and subset files and inherits the vLLM entrypoint.

```yaml
services:
  vllm-service:
    image: vllm-vocab-trim:0.32.0
    environment:
      LMHEAD_VOCAB_SUBSET_PATH: /opt/vocab_trim/data/zh_en_99.npy
```

The bundled Compose files below use a separate startup script to install the plugin from a bind mount. Use them as standalone alternatives to this workflow.

### 3. Start the service and verify the plugin

Run these commands in the directory containing your Compose file. Recreating the service interrupts active requests.

```bash
docker compose config -q
docker compose up -d --force-recreate vllm-service
docker compose logs -f vllm-service | grep 'vocab subset active'
```

For Gemma-4-26B-A4B with `zh_en_99.npy`, look for `vocab subset active: lm_head 262144 -> 98514 rows`. To run the baseline, remove `LMHEAD_VOCAB_SUBSET_PATH` and recreate the service with the same image.

## Model-specific examples

Run the following examples from the repository root. They use the original vLLM images or a local vLLM installation.

### Qwen4-35B-A3B-NVFP4

The default Qwen4 Compose setup uses `qwen4_target_mtp`. The draft proposes tokens and the target verifies them using the same 111,722-token subset. Both heads read **55% fewer rows** per step.

| Mode | Target rows | MTP draft rows |
|---|---:|---:|
| Baseline | 248,320 | 248,320 |
| Draft only (`qwen4_mtp`) | 248,320 | 111,722 |
| **Target + Draft** (`qwen4_target_mtp`) | **111,722** | **111,722** |

Install the plugin in a vLLM environment that supports `Qwen4ExpForCausalLM` and `Qwen4ExpMTP`. Then start your server with your usual MTP command in the same shell.

```bash
python3 -m pip install --no-deps --no-build-isolation .
export QWEN4_SUBSET_PATH="$PWD/data/qwen4_mtp.npy"
```

| Mode | Variable | Trimmed heads | Output |
|---|---|---|---|
| `qwen4_target_mtp` | `QWEN4_SUBSET_PATH` | Target model and MTP draft | Only tokens in the subset |
| `qwen4_mtp` | `QWEN4_MTP_SUBSET_PATH` | MTP draft only | Full vocabulary: drafts are verified by the full target head |
| `gemma4` | `LMHEAD_VOCAB_SUBSET_PATH` | Gemma4 | Only tokens in the subset |

Set only one variable; the plugin raises an error if more than one is set. Each mode is a module in [`src/plugin/modes/`](src/plugin/modes/). Look for `vocab subset active: lm_head 248320 -> 111722 rows` in the startup logs, once for `Qwen4ExpForCausalLM` and once for `Qwen4ExpMTP`. To disable the plugin, unset both variables and restart the server.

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

## Results

| Model and metric | Output rows | Baseline | With plugin | Speedup |
|---|---:|---:|---:|---:|
| Qwen4 MTP (Target + Draft), end-to-end throughput | 248,320 → 111,722 | 52.44 tok/s | 56.50 tok/s | **7.7%** |
| Gemma4, decode throughput | 262,144 → 98,514 | 33.19 tok/s | 41.06 tok/s | **23.7%** |

**Qwen4.** We ran four prompts three times each, one request at a time, with 256 output tokens per request. Mean latency fell **7.2%**, from 4.881 s to 4.531 s. MTP acceptance fell from 59.1% to 58.1%. Output text differed in all 12 pairs. We did not evaluate answer quality.

An nsys profile of one request shows the MTP draft `lm_head` GEMV fell from 5.25 ms to 2.69 ms per call (**−48.8%**), and its share of GPU kernel time fell from 22.4% to 12.5%. See the [Qwen4 profile report](docs/perf_qwen4.md).

**Gemma4.** One of three sample prompts produced different wording. The vocabulary can limit output in other languages. See the [benchmark report](docs/perf.md) and [comparison video](docs/baseline_vs_plugin.mp4).
