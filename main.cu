// Setup test: the GPU writes one number, the CPU reads it back.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void hello(int *out) { out[0] = 42; }

int main() {
    int *d_out = nullptr;
    int h_out = 0;

    cudaMalloc(&d_out, sizeof(int));
    hello<<<1, 1>>>(d_out);
    cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    printf("GPU returned %d (expected 42)\n", h_out);
    return h_out == 42 ? 0 : 1;
}
