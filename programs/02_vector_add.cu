// The "hello world" of CUDA: c[i] = a[i] + b[i], one thread per element.
// Shows: cudaMalloc / cudaMemcpy, a kernel launch, timing with CUDA events,
// and how much of the total is copying vs computing.
// gpulab: args 16777216
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
    if (i < n) c[i] = a[i] + b[i];                   // guard: last block may be partial
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 1 << 24;
    size_t bytes = n * sizeof(float);
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; ++i) { a[i] = i; b[i] = 2.0f * i; }

    float *da, *db, *dc;
    CHECK(cudaMalloc(&da, bytes)); CHECK(cudaMalloc(&db, bytes)); CHECK(cudaMalloc(&dc, bytes));
    cudaEvent_t t0, t1, t2, t3;
    cudaEventCreate(&t0); cudaEventCreate(&t1); cudaEventCreate(&t2); cudaEventCreate(&t3);

    cudaEventRecord(t0);
    CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
    cudaEventRecord(t1);
    int threads = 256, blocks = (n + threads - 1) / threads;
    add<<<blocks, threads>>>(da, db, dc, n);
    CHECK(cudaGetLastError());
    cudaEventRecord(t2);
    CHECK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));
    cudaEventRecord(t3);
    cudaEventSynchronize(t3);

    float up, kern, down;
    cudaEventElapsedTime(&up, t0, t1); cudaEventElapsedTime(&kern, t1, t2); cudaEventElapsedTime(&down, t2, t3);
    int bad = 0;
    for (int i = 0; i < n; ++i) bad += c[i] != 3.0f * i;

    printf("n = %d (%.1f MB per array), %d blocks x %d threads\n", n, bytes / 1e6, blocks, threads);
    printf("copy to GPU   : %7.3f ms\n", up);
    printf("kernel        : %7.3f ms  -> %.1f GB/s effective (3 arrays touched)\n", kern, 3.0 * bytes / kern / 1e6);
    printf("copy back     : %7.3f ms\n", down);
    printf("result        : %s\n", bad ? "WRONG" : "correct");
    cudaFree(da); cudaFree(db); cudaFree(dc);
    return bad != 0;
}
