#pragma once
// y = a*x + y on the GPU. Declared here, defined in saxpy.cu, called from main.cu.
void saxpy_gpu(int n, float a, const float* x, float* y);
