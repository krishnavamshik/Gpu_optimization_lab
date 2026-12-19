// Same matrix multiply, done by NVIDIA's library. Compare its GFLOP/s with your
// tiled kernel in 03 — that gap is what hand-tuning (register tiling, vector
// loads, tensor cores) buys. The line below links cuBLAS:
// gpulab: flags -lcublas
// gpulab: args 1024
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 1024;
    size_t bytes = (size_t)N * N * sizeof(float);
    std::vector<float> A(N * N, 1.0f), B(N * N, 2.0f), C(N * N);
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);

    cublasHandle_t h; cublasCreate(&h);
    const float alpha = 1.f, beta = 0.f;
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N);  // warm-up
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    const int reps = 10;
    cudaEventRecord(s);
    for (int r = 0; r < reps; ++r)
        cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms; cudaEventElapsedTime(&ms, s, e); ms /= reps;
    cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost);

    printf("cuBLAS SGEMM N=%d : %.3f ms  %.1f GFLOP/s\n", N, ms, 2.0 * N * N * N / ms / 1e6);
    printf("check: C[0] = %.1f (expect %.1f) -> %s\n", C[0], 2.0f * N, C[0] == 2.0f * N ? "correct" : "WRONG");
    cublasDestroy(h);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return C[0] != 2.0f * N;
}
