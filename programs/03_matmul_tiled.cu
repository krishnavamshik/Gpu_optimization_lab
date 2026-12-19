// Matrix multiply C = A x B (N x N), two ways:
//   naive : every thread reads a whole row of A and column of B from global memory
//   tiled : a block loads TILE x TILE pieces into shared memory once and reuses them
// The speed-up is the whole lesson of shared memory. Try args 512, 1024, 2048.
// gpulab: args 1024
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define TILE 16

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < N; ++k) acc += A[row * N + k] * B[k * N + col];
    C[row * N + col] = acc;
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;
    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int ac = t * TILE + threadIdx.x, br = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < N && ac < N) ? A[row * N + ac] : 0.f;
        Bs[threadIdx.y][threadIdx.x] = (br < N && col < N) ? B[br * N + col] : 0.f;
        __syncthreads();                        // tile fully loaded before anyone reads it
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();                        // everyone done before the tile is overwritten
    }
    if (row < N && col < N) C[row * N + col] = acc;
}

template <typename K>
float time_kernel(K kernel, dim3 grid, dim3 block, const float* A, const float* B, float* C, int N) {
    kernel<<<grid, block>>>(A, B, C, N);       // warm-up
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    const int reps = 5;
    cudaEventRecord(s);
    for (int r = 0; r < reps; ++r) kernel<<<grid, block>>>(A, B, C, N);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms; cudaEventElapsedTime(&ms, s, e);
    return ms / reps;
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 1024;
    size_t bytes = (size_t)N * N * sizeof(float);
    std::vector<float> A(N * N), B(N * N), C(N * N);
    for (int i = 0; i < N * N; ++i) { A[i] = (i % 7) * 0.1f; B[i] = (i % 5) * 0.2f; }
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    double flops = 2.0 * N * N * N;
    float t_naive = time_kernel(matmul_naive, grid, block, dA, dB, dC, N);
    float t_tiled = time_kernel(matmul_tiled, grid, block, dA, dB, dC, N);
    cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost);

    // spot-check a few entries against the CPU
    double worst = 0;
    for (int s = 0; s < 16; ++s) {
        int r = (s * 7919) % N, c = (s * 104729) % N;
        double ref = 0;
        for (int k = 0; k < N; ++k) ref += (double)A[r * N + k] * B[k * N + c];
        worst = fmax(worst, fabs(ref - C[r * N + c]) / fmax(1.0, fabs(ref)));
    }
    printf("N = %d\n", N);
    printf("naive : %8.3f ms  %7.1f GFLOP/s\n", t_naive, flops / t_naive / 1e6);
    printf("tiled : %8.3f ms  %7.1f GFLOP/s   (%.2fx faster)\n", t_tiled, flops / t_tiled / 1e6, t_naive / t_tiled);
    printf("check : max rel error %.2e -> %s\n", worst, worst < 1e-3 ? "correct" : "WRONG");
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return worst >= 1e-3;
}
