#include <cstdio>
#include <cstdlib>

__global__ void pixel_add(float *a, float *b, float *c, int N){
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index < N){
        c[index] = a[index] + b[index];
    }

}

int main()
{
    float ms = 0;
    int err_count = 0;
    const int N = 1920 * 1080 * 3 / 4; // floats in one camera frame
    int TPD = 256;
    int blocks  = (N + (TPD - 1))/256;
    int size  =  N * sizeof(float);
    float *a =nullptr, *b = nullptr, *c = nullptr;
    cudaMallocHost(&a,size);
    cudaMallocHost(&b,size);
    cudaMallocHost(&c,size);
    float *d_a = nullptr, *d_b = nullptr, *d_c;
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaEvent_t cuda_start, cuda_stop;
    for (int i = 0; i < N; i++)
    {
        a[i] = 1;
        b[i] = 2;
    }

    cudaEventCreate(&cuda_start);
    cudaEventCreate(&cuda_stop);
    cudaEventRecord(cuda_start);

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    cudaEventRecord(cuda_stop);
    cudaEventSynchronize(cuda_stop);

    cudaEventElapsedTime(&ms, cuda_start, cuda_stop);

    printf("latency for memcpy in ms %.4f\n", ms);
    
    for(int i=0; i<10; i++){
    cudaEventRecord(cuda_start);
    pixel_add<<< blocks,TPD >>>(d_a,d_b,d_c,N);
    cudaEventRecord(cuda_stop);
    cudaEventSynchronize(cuda_stop);
    cudaEventElapsedTime(&ms, cuda_start,cuda_stop);

    printf("latency for adding in ms %.4f\n", ms);
    }

    cudaEventRecord(cuda_start);
    cudaMemcpy(c,d_c,size,cudaMemcpyDeviceToHost);
    cudaEventRecord(cuda_stop);
    cudaEventSynchronize(cuda_stop);
    cudaEventElapsedTime(&ms, cuda_start, cuda_stop);
     for(int i = 0; i < N; i++){
         if(c[i] != 3.0){
             err_count++;
             printf("Result is wrong %f, at index %d, error count : %d", c[i],i,err_count);  
         }

     }
    if(err_count == 0){
        printf("Everything is fine!\n");
    }
    printf("Latency of copy back in ms %.4f\n",ms);

    // i think it will be .775ms as my hardwarespeed is 16GB/s and 12.4 mb through 16GB/s bus my calculation says this(was wrong max gb/s is 8)
    // As we used cudaMallocHost it should reduce extra copy so almost half but i wont get less than 1.5 so 1.7

    printf("total :%.1f MB\n", ((float)N * sizeof(float) / 1000000) * 2);
    // i think it will be 6.22 mb as N = 15,55,200  and size of each array would be *4 and result in conversion to mb

    cudaFreeHost(a);
    cudaFreeHost(b);
    cudaFreeHost(c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}