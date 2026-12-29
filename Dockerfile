# syntax=docker/dockerfile:1

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder

ARG LLAMA_OMNI_COMMIT=7908efa
ARG CUDA_ARCHITECTURES="75-real;75-virtual"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        ninja-build \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --filter=blob:none https://github.com/tc-mb/llama.cpp-omni.git . \
    && git checkout ${LLAMA_OMNI_COMMIT}

# Fix duplicate explicit template instantiation when LLAMA_MAX_LAYERS == 512
RUN sed -i 's|^\([[:space:]]*template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>.*\)|// \1|' src/llama-model-loader.cpp

COPY worker/voxcpm2_worker.cpp tools/omni/voxcpm2/voxcpm2_worker.cpp
RUN printf '\nadd_executable(voxcpm2-worker voxcpm2/voxcpm2_worker.cpp)\ntarget_link_libraries(voxcpm2-worker PRIVATE voxcpm2_runtime llama-common ggml Threads::Threads)\ntarget_include_directories(voxcpm2-worker PRIVATE voxcpm2 ../../vendor)\ntarget_compile_features(voxcpm2-worker PRIVATE cxx_std_17)\n' >> tools/omni/CMakeLists.txt

RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=OFF \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
        -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_CURL=OFF \
    && cmake --build build --target voxcpm2-worker -j"$(nproc)"

RUN mkdir -p /out \
    && cp build/bin/voxcpm2-worker /out/ \
    && cp -a build/bin/libggml*.so* build/bin/libllama*.so* /out/

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    LD_LIBRARY_PATH=/opt/voxcpm \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        ffmpeg \
        libgomp1 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir \
        fastapi==0.115.12 \
        uvicorn==0.34.2 \
        pydantic==2.11.4

COPY --from=builder /out/ /opt/voxcpm/
COPY server/app.py /app/app.py

WORKDIR /app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["/opt/venv/bin/uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
