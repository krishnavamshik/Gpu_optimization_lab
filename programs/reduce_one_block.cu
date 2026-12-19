#include <cstdio>
#include <cstdlib>

__global__ void pixel_add(float *a, int N)
{
    __shared__ float buf[256];

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    while (index < N)
    {
        buf[index] = a[index];
        index++;
    }
    __syncthreads();

    index = blockIdx.x * blockDim.x + threadIdx.x;
    while (index < N)
    {
        buf[index] += a[index];
        index++;
    }
    __syncthreads();
}

int main()
{
    float ms = 0;
    const int N = 256; // floats in one camera frame
    int TPD = 256;
    int blocks = (N + (TPD - 1)) / 256;
    int size = N * sizeof(float);
    float *a = nullptr;
    cudaMallocHost(&a, size);

    cudaEvent_t cuda_start, cuda_stop;
    for (int i = 0; i < N; i++)
    {
        a[i] = 1;
    }

    cudaEventCreate(&cuda_start);
    cudaEventCreate(&cuda_stop);
    cudaEventRecord(cuda_start);
    pixel_add<<<blocks, TPD>>>(a, N);
    cudaEventRecord(cuda_stop);
    cudaError_t err = cudaEventSynchronize(cuda_stop);
    printf("GPU says: %s\n", cudaGetErrorString(err));
    cudaEventElapsedTime(&ms, cuda_start, cuda_stop);
    printf("latency for adding in ms %.4f\n", ms);

    cudaFreeHost(a);
}
