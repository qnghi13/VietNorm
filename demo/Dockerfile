# HF Space (Docker, CPU miễn phí 2 vCPU): llama.cpp b10999 bản CPU + FastAPI (vlnorm.demo_app), không torch.
# Build từ thư mục do `python -m vlnorm.demo_bundle --out build/space --model_repo <user>/<repo>` tạo ra.

# ---------- llama-server ----------
FROM python:3.12-slim AS llama
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates libssl-dev \
    && rm -rf /var/lib/apt/lists/*
ARG LLAMA_TAG=b10999
RUN git clone --depth 1 -b ${LLAMA_TAG} https://github.com/ggml-org/llama.cpp /src
# CPU lúc chạy trên HF có thể khác máy build: không dùng -march=native; build mọi biến thể CPU (AVX2, AVX-512, ...)
# thành thư viện nạp lúc chạy, llama-server chọn biến thể tốt nhất mà CPU hỗ trợ.
RUN cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DBUILD_SHARED_LIBS=ON \
        -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    && cmake --build /build -j"$(nproc)" --target llama-server \
        $(cmake --build /build --target help | grep -o 'ggml-cpu[a-z0-9_-]*' | sort -u) \
    && mkdir -p /opt/llama && cp /build/bin/llama-server /build/bin/*.so* /opt/llama/

# ---------- app ----------
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3 && rm -rf /var/lib/apt/lists/*
# Cùng phiên bản với môi trường đã chạy test (tokenizer + chat template phải dựng ra đúng id như lúc chấm dev)
RUN pip install --no-cache-dir fastapi==0.168.0 uvicorn==0.56.0 transformers==5.25.1 tokenizers==0.23.3 \
    jinja2==3.1.6 huggingface_hub==2.5.0
COPY --from=llama /opt/llama /opt/llama
ENV LD_LIBRARY_PATH=/opt/llama

# Model tải lúc build (nằm sẵn trong image → Space thức dậy nhanh hơn).
ARG MODEL_REPO=HF_USER/vilexnorm-gemma4-e2b-gguf
ARG MODEL_FILE=gemma4-e2b-vilexnorm-Q4_K_M.gguf
ARG TOKENIZER_REPO=HF_USER/vilexnorm-gemma4-e2b-gguf
RUN python -c "from huggingface_hub import hf_hub_download, snapshot_download as s; \
hf_hub_download('${MODEL_REPO}', '${MODEL_FILE}', local_dir='/models'); \
s('${TOKENIZER_REPO}', local_dir='/models/tokenizer', allow_patterns=['tokenizer*.json', 'special_tokens_map.json', 'chat_template.jinja', '*.model', 'config.json'])"

RUN useradd -m -u 1000 user
WORKDIR /app
COPY vlnorm /app/vlnorm
COPY static /app/static
ENV PYTHONPATH=/app STATIC_DIR=/app/static TOKENIZER_DIR=/models/tokenizer MODEL_PATH=/models/${MODEL_FILE} \
    LLAMA_SERVER=/opt/llama/llama-server PORT=7860 THREADS=2 HF_HUB_OFFLINE=1
USER user
EXPOSE 7860
CMD ["python", "-m", "vlnorm.demo_app"]
