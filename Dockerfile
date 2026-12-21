# Match the encoder used for the archived MP3 benchmark.
ARG CUDNN_VERSION=9.7.1.26-1

FROM node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS node
FROM node AS frontend
WORKDIR /web
COPY web/package*.json ./
RUN npm ci --no-fund --no-audit
COPY web/index.html web/tsconfig.json ./
COPY web/src src
COPY web/public public
RUN npm run build

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS toolchain
ARG CUDNN_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends \
    libcudnn9-cuda-12=${CUDNN_VERSION} \
    ca-certificates cmake g++ git ninja-build libarchive-dev libsndfile1-dev libsoxr-dev \
    && rm -rf /var/lib/apt/lists/*

FROM toolchain AS dev
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm
RUN apt-get update && apt-get install -y --no-install-recommends \
    clang-format gdb \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
ENV MUSIC_SEARCH_DEV_CONTAINER=1 \
    PATH="${PATH}:/workspace/build/docker"
USER ubuntu
CMD ["bash"]

FROM toolchain AS build
WORKDIR /src
COPY CMakeLists.txt .
COPY cmake cmake
COPY modules modules
COPY apps apps

# Docker builds normally cannot see the host GPU. Select targets explicitly.
ARG CUDA_ARCHITECTURES="75-real;80-real;86-real;89-real;90-real;100-real;120"
RUN --mount=type=cache,id=music_search_deps,target=/build/_deps,sharing=locked \
    cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTING=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" -DCMAKE_SKIP_RPATH=ON \
    && cmake --build /build --parallel 4 \
    && cp -a /build/_deps/onnxruntime-src/lib /opt/onnxruntime \
    && cp /build/_deps/duckdb-src/libduckdb.so /opt/libduckdb.so

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04 AS runtime
ARG CUDNN_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends \
    libcudnn9-cuda-12=${CUDNN_VERSION} \
    libarchive13t64 libsndfile1 libsoxr0 zlib1g \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/onnxruntime/ /usr/local/lib/
COPY --from=build /opt/libduckdb.so /usr/local/lib/
COPY --from=build /build/music_search_server /build/music_search /build/music_search_encode /build/music_search_train /usr/local/bin/
# Verify the provider again with only the runtime libraries installed.
RUN ldconfig && music_search --help && music_search_server --help \
    && ldd /usr/local/lib/libonnxruntime_providers_cuda.so > /tmp/onnx-libs \
    && ! grep 'not found' /tmp/onnx-libs && rm /tmp/onnx-libs
WORKDIR /app
COPY --from=frontend /web/dist web/dist
EXPOSE 8080
COPY assets assets
COPY models models
USER ubuntu
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "music_search"]
CMD ["--help"]
