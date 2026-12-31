#!/usr/bin/env bash
set -euo pipefail
image=${1:?Pass the local image tag}
version=${2:-v0.35.0}
run=(docker run --rm --pull=never --network=none -i -e OMP_NUM_THREADS=2
     -e HF_HUB_OFFLINE=1 -e EXPECTED_VLLM_VERSION="$version" --entrypoint python3)
for mode in "" LMHEAD_VOCAB_SUBSET_PATH=/plugin/data/zh_en_99.npy \
    GEMMA4_MTP_SUBSET_PATH=/plugin/data/zh_en_99.npy \
    GEMMA4_SUBSET_PATH=/plugin/data/zh_en_99.npy \
    QWEN4_MTP_SUBSET_PATH=/plugin/data/qwen4_mtp.npy \
    QWEN4_SUBSET_PATH=/plugin/data/qwen4_mtp.npy; do
    "${run[@]}" ${mode:+-e "$mode"} "$image" - < src/tests/check_image.py
done
# Run the numerical tests against the installed package.
sed 's/from plugin.core import/from vocab_trim.core import/' src/tests/test_core.py |
    "${run[@]}" "$image" -
