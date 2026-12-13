#include <cstdio>
#include <cstdlib>

const int N = 1920 * 1080 * 3 / 4; // floats in one camera frame

int main()
{
    float ms = 0;
    float *a = nullptr;
    float *b = nullptr;
    float *d_a = nullptr, *d_b = nullptr;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMallocHost(&a, N * sizeof(float)); // left frame
    cudaMallocHost(&b, N * sizeof(float));

    cudaEvent_t cuda_start, cuda_stop;
    for (int i = 0; i < N; i++)
    {
        a[i] = 1;
        b[i] = 2;
    }

    cudaEventCreate(&cuda_start);
    cudaEventCreate(&cuda_stop);
    cudaEventRecord(cuda_start);

    cudaMemcpy(d_a, a, (N * sizeof(float)), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, (N * sizeof(float)), cudaMemcpyHostToDevice);

    cudaEventRecord(cuda_stop);
    cudaEventSynchronize(cuda_stop);

    cudaEventElapsedTime(&ms, cuda_start, cuda_stop);

    printf("latency in ms %.4f\n", ms);
    // i think it will be .775ms as my hardwarespeed is 16GB/s and 12.4 mb through 16GB/s bus my calculation says this(was wrong max gb/s is 8)
    // As we used cudaMallocHost it should reduce extra copy so almost half but i wont get less than 1.5 so 1.7

    printf("total :%.1f MB\n", ((float)N * sizeof(float) / 1000000) * 2);
    // i think it will be 6.22 mb as N = 15,55,200  and size of each array would be *4 and result in conversion to mb

    cudaFreeHost(a);
    cudaFreeHost(b);
    cudaFree(d_a);
    cudaFree(d_b);
}