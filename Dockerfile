# ENDOR's dependencies and source snapshot. Runners are built on the machine that runs them.
# Build for Linux x86-64 on a CPU compatible with the intended runtime machine.
FROM ubuntu:24.04

ARG ENDOR_SOURCE_COMMIT=unknown
LABEL org.opencontainers.image.revision=$ENDOR_SOURCE_COMMIT

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates git wget perl tar bzip2 xz-utils \
    procps util-linux libgomp1 numactl && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/endor

# Install dependencies before copying the rest of the source to keep this layer reusable.
COPY requirements.txt ./
COPY experiments/install_dependencies.sh experiments/install_dependencies.sh
COPY src/endor/torch-requirements-cpu.txt src/endor/torch-requirements-cpu.txt
RUN ENDOR_INSTALL_JOBS=4 bash experiments/install_dependencies.sh /opt/endor-deps && \
    /opt/endor-deps/python/bin/python -m venv /opt/endor-deps/torch && \
    /opt/endor-deps/torch/bin/python -m pip install -r src/endor/torch-requirements-cpu.txt

# The bundled GLOVE10K subset is included; full datasets and run artifacts stay outside the image.
COPY . .
ENV ENDOR_DEPS_DIR=/opt/endor-deps \
    ENDOR_TORCH_ENV_DIRECTORY=/opt/endor-deps/torch \
    ENDOR_SKIP_DEPENDENCY_INSTALL=1 \
    ENDOR_SOURCE_COMMIT=$ENDOR_SOURCE_COMMIT \
    PATH=/opt/endor-deps/python/bin:$PATH \
    HOME=/tmp

# Mount a writable host directory at /work to retain the run and its results.
CMD ["bash", "experiments/quick-test.sh", "/work"]
