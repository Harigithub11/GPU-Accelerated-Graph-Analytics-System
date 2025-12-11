#ifndef DEVICE_UTILS_CUH
#define DEVICE_UTILS_CUH

#include <cuda_runtime.h>

// Device-side reduction to check if any thread set a flag
__device__ inline void deviceReduceOR(bool* d_flag, bool thread_val) {
    if (thread_val) {
        *d_flag = true;
    }
}

// Atomic minimum for float - correct implementation using CAS loop
__device__ inline float atomicMinFloat(float* addr, float value) {
    unsigned int* address_as_uint = (unsigned int*)addr;
    unsigned int old = *address_as_uint, assumed;

    do {
        assumed = old;
        // Only update if new value is smaller
        if (__uint_as_float(assumed) <= value) break;
        old = atomicCAS(address_as_uint, assumed, __float_as_uint(value));
    } while (assumed != old);

    return __uint_as_float(old);
}

// Block-level reduction using shared memory
template<typename T>
__device__ T blockReduceSum(T val) {
    __shared__ T shared[32]; // One element per warp
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    // Warp-level reduction
    for (int offset = warpSize/2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    // Write result for this warp to shared memory
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    // Final reduction by first warp
    if (wid == 0) {
        val = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : 0;
        for (int offset = warpSize/2; offset > 0; offset /= 2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
    }

    return val;
}

// Kernel to initialize an array with a value
template<typename T>
__global__ void initArray(T* array, T value, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        array[idx] = value;
    }
}

#endif // DEVICE_UTILS_CUH
