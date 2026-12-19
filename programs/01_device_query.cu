// What GPU am I on? Prints the properties that matter when you size kernels.
#include <cstdio>
#include <cuda_runtime.h>

int main() {
    int n = 0;
    cudaGetDeviceCount(&n);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        int clockKHz = 0, busWidth = 0;
        cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, d);
        cudaDeviceGetAttribute(&busWidth, cudaDevAttrGlobalMemoryBusWidth, d);
        printf("GPU %d: %s  (compute capability %d.%d)\n", d, p.name, p.major, p.minor);
        printf("  SMs                  : %d\n", p.multiProcessorCount);
        printf("  max threads / block  : %d\n", p.maxThreadsPerBlock);
        printf("  max threads / SM     : %d\n", p.maxThreadsPerMultiProcessor);
        printf("  warp size            : %d\n", p.warpSize);
        printf("  shared mem / block   : %zu KB\n", p.sharedMemPerBlock / 1024);
        printf("  shared mem / SM      : %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
        printf("  registers / block    : %d\n", p.regsPerBlock);
        printf("  L2 cache             : %d KB\n", p.l2CacheSize / 1024);
        printf("  global memory        : %.1f GB (shared with the CPU on Jetson)\n", p.totalGlobalMem / 1e9);
        printf("  integrated (iGPU)    : %s\n", p.integrated ? "yes" : "no");
        printf("  GPU clock            : %d MHz\n", clockKHz / 1000);
        // Jetson reports the GPU clock as the memory clock, so no "peak bandwidth" here:
        // measure it instead (02_vector_add prints the effective GB/s).
        printf("  memory bus width     : %d-bit\n", busWidth);
    }
    return 0;
}
