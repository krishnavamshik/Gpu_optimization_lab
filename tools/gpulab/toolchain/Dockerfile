# gpulab cross-compiler: runs on the x86 laptop, produces aarch64 binaries for
# devkit-five (Jetson Orin, L4T R36.5 = Ubuntu 22.04 / glibc 2.35 / CUDA 12.6).
# Same Ubuntu release as the device so the binaries link against the same glibc.
# Nothing is ever compiled on the devkit.
FROM ubuntu:22.04
ARG CUDA=12-6
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates wget make gcc-aarch64-linux-gnu g++-aarch64-linux-gnu \
 && wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
 && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb \
 && echo "deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/cross-linux-aarch64/ /" \
        > /etc/apt/sources.list.d/cuda-cross-aarch64.list \
 && apt-get update && apt-get install -y --no-install-recommends \
        cuda-nvcc-${CUDA} cuda-cross-aarch64-${CUDA} \
 && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda/bin:${PATH}
WORKDIR /src
