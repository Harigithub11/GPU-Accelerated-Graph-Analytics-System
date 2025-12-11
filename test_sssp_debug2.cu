#include <iostream>
#include <cuda_runtime.h>
#include <limits>
#include "src/gpu/kernels/device_utils.cuh"

// Test kernel to check INFINITY behavior
__global__ void test_infinity_kernel(float* test_values, int* results) {
    int idx = threadIdx.x;
    float val = test_values[idx];

    // Test different ways to check for infinity
    results[idx * 4 + 0] = (val < INFINITY) ? 1 : 0;
    results[idx * 4 + 1] = (!isinf(val)) ? 1 : 0;
    results[idx * 4 + 2] = (val != INFINITY) ? 1 : 0;
    results[idx * 4 + 3] = isfinite(val) ? 1 : 0;
}

int main() {
    const float INF = std::numeric_limits<float>::infinity();

    // Test values: 0.0, 1.0, 100.0, inf
    float h_test[4] = {0.0f, 1.0f, 100.0f, INF};
    float *d_test;
    int *d_results, h_results[16];

    cudaMalloc(&d_test, 4 * sizeof(float));
    cudaMalloc(&d_results, 16 * sizeof(int));

    cudaMemcpy(d_test, h_test, 4 * sizeof(float), cudaMemcpyHostToDevice);

    test_infinity_kernel<<<1, 4>>>(d_test, d_results);

    cudaMemcpy(h_results, d_results, 16 * sizeof(int), cudaMemcpyDeviceToHost);

    const char* tests[] = {"val < INFINITY", "!isinf(val)", "val != INFINITY", "isfinite(val)"};

    for (int i = 0; i < 4; i++) {
        std::cout << "Value: " << h_test[i] << "\n";
        for (int j = 0; j < 4; j++) {
            std::cout << "  " << tests[j] << " = " << h_results[i * 4 + j] << "\n";
        }
        std::cout << "\n";
    }

    cudaFree(d_test);
    cudaFree(d_results);

    return 0;
}
