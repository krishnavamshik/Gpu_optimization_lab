// gpulab: args 1024
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void kernel(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = i * 2.0f;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 1024;
    float* x;
    cudaMallocManaged(&x, n * sizeof(float));
    kernel<<<(n + 255) / 256, 256>>>(x, n);
    cudaError_t e = cudaDeviceSynchronize();
    printf("%s  x[%d] = %.1f\n", cudaGetErrorString(e), n - 1, x[n - 1]);
    cudaFree(x);
    return e != cudaSuccess;
}
