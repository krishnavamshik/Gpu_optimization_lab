// A folder = one program: every .cu/.cpp/.c in it is compiled into one binary.
// Also shows unified (managed) memory — on Jetson the CPU and GPU share the same
// RAM, so there is no copy at all — and writing an output file, which gpulab
// copies back into results/<run>/files/.
#include <cstdio>
#include <cuda_runtime.h>
#include "saxpy.cuh"

int main() {
    const int n = 1 << 20;
    float *x, *y;
    cudaMallocManaged(&x, n * sizeof(float));   // one pointer, valid on CPU and GPU
    cudaMallocManaged(&y, n * sizeof(float));
    for (int i = 0; i < n; ++i) { x[i] = 1.0f; y[i] = i; }
    saxpy_gpu(n, 2.0f, x, y);

    FILE* f = fopen("saxpy_out.csv", "w");
    fprintf(f, "i,y\n");
    for (int i = 0; i < 10; ++i) fprintf(f, "%d,%.1f\n", i, y[i]);
    fclose(f);
    printf("y[0..3] = %.1f %.1f %.1f %.1f (expect 2 3 4 5); wrote saxpy_out.csv\n", y[0], y[1], y[2], y[3]);
    cudaFree(x); cudaFree(y);
    return 0;
}
