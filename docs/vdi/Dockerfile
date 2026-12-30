FROM vllm/vllm-openai:v0.32.0-cu129

RUN --mount=type=bind,target=/src,rw \
    python3 -m pip install --no-index --no-cache-dir --no-deps --no-build-isolation /src

COPY data/*.npy /plugin/data/
ENV LMHEAD_VOCAB_SUBSET_PATH=/plugin/data/zh_en_99.npy
