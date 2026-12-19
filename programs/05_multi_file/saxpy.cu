#include "saxpy.cuh"
#include <cuda_runtime.h>

__global__ static void saxpy_kernel(int n, float a, const float* x, float* y) {
    // grid-stride loop: works for any n, whatever the grid size
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        y[i] = a * x[i] + y[i];
}

void saxpy_gpu(int n, float a, const float* x, float* y) {
    saxpy_kernel<<<64, 256>>>(n, a, x, y);
    cudaDeviceSynchronize();
}
