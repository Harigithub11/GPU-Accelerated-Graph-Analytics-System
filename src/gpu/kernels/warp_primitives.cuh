#ifndef WARP_PRIMITIVES_CUH
#define WARP_PRIMITIVES_CUH

#include <cuda_runtime.h>

// Warp-Level Primitive Library
// Optimized intra-warp communication and reductions
// Reduces atomic contention by 32x per warp

// Warp size constant
#define WARP_SIZE 32

// Warp-level minimum reduction using shuffle
// Reduces a value across all threads in a warp
__device__ inline int warpReduceMin(int val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        int other = __shfl_down_sync(0xffffffff, val, offset);
        val = min(val, other);
    }
    return val;
}

// Warp-level maximum reduction using shuffle
__device__ inline int warpReduceMax(int val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        int other = __shfl_down_sync(0xffffffff, val, offset);
        val = max(val, other);
    }
    return val;
}

// Warp-level sum reduction using shuffle
__device__ inline int warpReduceSum(int val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Warp-level minimum reduction for floats
__device__ inline float warpReduceMinFloat(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffff, val, offset);
        val = fminf(val, other);
    }
    return val;
}

// Block-level minimum reduction using warp primitives
// More efficient than naive shared memory approach
template<int BLOCK_SIZE>
__device__ inline int blockReduceMin(int val) {
    static_assert(BLOCK_SIZE <= 1024, "Block size too large");

    __shared__ int shared[BLOCK_SIZE / WARP_SIZE];

    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    // Warp-level reduction
    val = warpReduceMin(val);

    // Write warp results to shared memory
    if (lane == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();

    // Final reduction by first warp
    if (warp_id == 0) {
        val = (threadIdx.x < BLOCK_SIZE / WARP_SIZE) ? shared[lane] : INT_MAX;
        val = warpReduceMin(val);
    }

    return val;
}

// Block-level sum reduction using warp primitives
template<int BLOCK_SIZE>
__device__ inline int blockReduceSum(int val) {
    static_assert(BLOCK_SIZE <= 1024, "Block size too large");

    __shared__ int shared[BLOCK_SIZE / WARP_SIZE];

    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    // Warp-level reduction
    val = warpReduceSum(val);

    // Write warp results to shared memory
    if (lane == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();

    // Final reduction by first warp
    if (warp_id == 0) {
        val = (threadIdx.x < BLOCK_SIZE / WARP_SIZE) ? shared[lane] : 0;
        val = warpReduceSum(val);
    }

    return val;
}

// Warp-level ballot - returns mask of threads satisfying predicate
__device__ inline unsigned int warpBallot(bool predicate) {
    return __ballot_sync(0xffffffff, predicate);
}

// Count number of threads in warp satisfying predicate
__device__ inline int warpPopCount(bool predicate) {
    unsigned int mask = __ballot_sync(0xffffffff, predicate);
    return __popc(mask);
}

// Warp-level any - returns true if any thread satisfies predicate
__device__ inline bool warpAny(bool predicate) {
    return __any_sync(0xffffffff, predicate);
}

// Warp-level all - returns true if all threads satisfy predicate
__device__ inline bool warpAll(bool predicate) {
    return __all_sync(0xffffffff, predicate);
}

// Broadcast value from specified lane to all threads in warp
__device__ inline int warpBroadcast(int val, int src_lane) {
    return __shfl_sync(0xffffffff, val, src_lane);
}

// Warp-level prefix sum (exclusive scan)
__device__ inline int warpScanExclusive(int val) {
    int result = 0;
    for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
        int temp = __shfl_up_sync(0xffffffff, val, offset);
        if (threadIdx.x % WARP_SIZE >= offset) {
            val += temp;
        }
    }
    // Shift right to make exclusive
    result = __shfl_up_sync(0xffffffff, val, 1);
    if (threadIdx.x % WARP_SIZE == 0) result = 0;
    return result;
}

#endif // WARP_PRIMITIVES_CUH
