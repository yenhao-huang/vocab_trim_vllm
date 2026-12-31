# vocab_trim

At each decoding step, the output layer (`lm_head`) reads one row of weights per token in the vocabulary. On GPUs such as the NVIDIA L40 and GB10, memory bandwidth can limit how quickly the layer reads these weights.

This vLLM plugin computes logits for a subset of the vocabulary. The output layer reads fewer weights and performs fewer calculations per step.

## Features

1. **Multiple vLLM versions** — v0.35.0, v0.32.0, v0.22.0
2. **Multiple models** — Gemma4, Qwen4
3. **MTP support** — trim the draft alone or both the target and draft for Gemma4 and Qwen4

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

## How to use

### 1. Pull the image

On your Docker host, pull the tag for your vLLM version. The example uses `v0.35.0`. Use the same tag in Compose.

```bash
docker pull ghcr.io/yenhao-huang/vocab-trim-vllm:v0.35.0
```

### 2. Update Docker Compose

In your existing vLLM service, replace the image and set one subset variable. This example enables Gemma4 trimming. Keep your service name, model mount, GPU settings, ports and server arguments.

```yaml
services:
  vllm-service:
    image: ghcr.io/yenhao-huang/vocab-trim-vllm:v0.35.0
    environment:
      LMHEAD_VOCAB_SUBSET_PATH: /plugin/data/zh_en_99.npy
```

For Qwen4 MTP on `v0.32.0` or `v0.35.0`, keep your MTP arguments and replace the Gemma4 variable with one of the [Qwen4 settings](#configuration). If you previously installed the plugin at startup, remove that install step and the repository mount at `/plugin` so the container uses the bundled files.

### 3. Apply and verify

Run these commands next to your Compose file, replacing `vllm-service` with your service name. Recreating the service interrupts active requests.

```bash
docker compose config -q
docker compose up -d --no-deps vllm-service
docker compose logs -f vllm-service | grep 'vocab subset active'
```

For Gemma-4-26B-A4B, look for `vocab subset active: lm_head 262144 -> 98514 rows`. For Qwen4, expect `248320 -> 111722 rows` once per trimmed head.

## Configuration

Set one variable from the table. To disable trimming in the GHCR image, leave all subset variables unset or empty and recreate the service. See the [mode implementations](src/plugin/modes/) for details.

| Mode | Compose environment variable | Bundled subset | Output |
|---|---|---|---|
| Gemma4 draft only | `GEMMA4_MTP_SUBSET_PATH` | `/plugin/data/zh_en_99.npy` | Full vocabulary |
| Gemma4 target and draft | `GEMMA4_SUBSET_PATH` | `/plugin/data/zh_en_99.npy` | Restricted to the subset |
| Gemma4 verified target + draft | `GEMMA4_LOSSLESS_SUBSET_PATH` | `/plugin/data/zh_en_99.npy` | [Verified top-k](#gemma4-verified-target-screening-experimental) |
| Gemma4 target only | `LMHEAD_VOCAB_SUBSET_PATH` | `/plugin/data/zh_en_99.npy` | Restricted to the subset |
| Qwen4 draft only | `QWEN4_MTP_SUBSET_PATH` | `/plugin/data/qwen4_mtp.npy` | Full vocabulary |
| Qwen4 target and draft | `QWEN4_SUBSET_PATH` | `/plugin/data/qwen4_mtp.npy` | Restricted to the subset |

For Gemma4 MTP, keep your existing assistant model mount and `--speculative-config`. The assistant must use `use_ordered_embeddings=false`. Leave `use_local_argmax_reduction=false` (the default) because local argmax bypasses the trimmed `compute_logits` path. To trim only the draft in a Compose service that already sets the target variable, use:

```yaml
environment:
  LMHEAD_VOCAB_SUBSET_PATH: ""
  GEMMA4_MTP_SUBSET_PATH: /plugin/data/zh_en_99.npy
```

To trim both heads, replace `GEMMA4_MTP_SUBSET_PATH` with `GEMMA4_SUBSET_PATH`. Check the `vocab subset active` logs for `Gemma4MTP` in both modes and `Gemma4ForCausalLM` only when trimming the target too.

### Gemma4 verified target screening (experimental)

Use the plugin from this branch with vLLM 0.35.0, an unquantized BF16 head,
TP=1, eager execution and a static checkpoint. Keep the existing MTP arguments.
The optional [exact-lm-head](https://github.com/bbopen/exact-lm-head) CUDA
extension needs its source tree, nvcc, a C++ compiler and Ninja. Pin the
checkout because the plugin reads the kernel workspace's upper bounds.

```bash
git clone https://github.com/bbopen/exact-lm-head.git
git -C exact-lm-head checkout d1a805abc49bd8863f36f85bacee389217047fb1
```

Add the mount to the service, preserve any existing PYTHONPATH entries and
clear the other subset variables. The extension builds on first use.

```yaml
volumes:
  - ./exact-lm-head:/opt/exact-lm-head:ro
environment:
  PYTHONPATH: /opt/exact-lm-head
  EXACT_LM_HEAD_BUILD_DIR: /tmp/exact-lm-head
  GEMMA4_LOSSLESS_SUBSET_PATH: /plugin/data/zh_en_99.npy
```

The keep list applies only to the draft. The target screens the full vocabulary
using INT8 bounds, then rescores possible boundary ties in BF16. For plain
positive-temperature requests with top-k from 1 to 64, it checks every score
at or above the full BF16 64th score, including ties after soft-capping.
When the CUDA candidate buffer overflows, the kernel runs its own fallback.
The plugin then tries up to 1,024 high-scoring INT8 proposals per position
(8,192 per batch) and subjects them to the same mandatory dense verification.
It returns the original logits on a mismatch, invalid bounds, or unsupported
batch, including penalties, grammar masks, logprobs or more than 32 rows.
Prompt scoring uses the original head.

This is a correctness prototype. Every screened batch still pays for the full
target projection and GPU synchronization. Allow extra memory for the packed
INT8 weights (about 1.31 GiB for 262144 × 5376), workspace, draft subset and
packing temporaries. No throughput gain or identical sampled text is promised.

Run `python3 src/tests/test_gemma4_lossless.py` from the repository root.
Set `TEST_INT8_HEAD=1` with the CUDA checkout on PYTHONPATH to include the
kernel test.

<details>
<summary>Alternative setup with a local checkout and the original vLLM images</summary>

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

</details>

## Methodology

1. **Rank tokens.** [trim_vocab.py](src/tools/trim_vocab.py) counts tokens in English mC4 using each model’s tokenizer. It selects the most frequent tokens until they cover 99% of occurrences.
2. **Build the vocabulary.** Keep ASCII tokens from that selection, then add Han characters, punctuation, byte tokens, special tokens, and chat template tokens. Save each model’s token IDs in a separate `.npy` file.
3. **Select output weights.** The [plugin](src/plugin/__init__.py) copies the corresponding rows from `lm_head`. Trimming the target limits output to the subset. In draft-only mode the target verifies proposals against the full vocabulary.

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

Trimming the target vocabulary can change wording and restrict multilingual output. The subset excludes some low-frequency English tokens, accented characters, emoji and tokens containing Japanese, Korean or Arabic. For Gemma4 or Qwen4 with MTP, choose draft-only mode to keep the full output vocabulary.

Output text differed in all 12 Qwen4 request pairs and in one of three Gemma4 examples. We did not systematically evaluate answer quality.
