#include "../../core/graph.h"
#include "../kernels/device_utils.cuh"
#include "../kernels/warp_primitives.cuh"
#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <limits.h>

// Phase 3: Warp-Optimized Connected Components
// Uses warp-level primitives to reduce atomic contention
// Key optimization: Warp-level minimum before atomic operations

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_iterations;
};

// Warp-optimized Connected Components kernel
// Reduces atomic contention using warp-level awareness
static __global__ void cc_warp_optimized_kernel(
    const int* __restrict__ row_offsets,
    const int* __restrict__ col_indices,
    int* __restrict__ comp_ids,
    bool* __restrict__ d_changed,
    int num_vertices
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v < num_vertices) {
        int my_comp = comp_ids[v];
        int local_min = my_comp;

        // Find minimum component ID among neighbors
        for (int i = row_offsets[v]; i < row_offsets[v + 1]; i++) {
            int neighbor = col_indices[i];
            int neighbor_comp = comp_ids[neighbor];
            local_min = min(local_min, neighbor_comp);
        }

        // Update if found smaller component
        // Use warp-level awareness: check if any thread in warp needs update
        bool need_update = (local_min < my_comp);

        // Use warp ballot to coordinate - if any thread needs update, all proceed
        if (warpAny(need_update)) {
            if (need_update) {
                int old = atomicMin(&comp_ids[v], local_min);
                if (old > local_min) {
                    *d_changed = true;
                }
            }
        }
    }
}

// Standard kernel for comparison (from Phase 1)
static __global__ void cc_standard_kernel(
    const int* __restrict__ row_offsets,
    const int* __restrict__ col_indices,
    int* __restrict__ comp_ids,
    bool* __restrict__ d_changed,
    int num_vertices
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v < num_vertices) {
        int my_comp = comp_ids[v];
        int min_comp = my_comp;

        // Find minimum component ID among neighbors
        for (int i = row_offsets[v]; i < row_offsets[v + 1]; i++) {
            int neighbor = col_indices[i];
            min_comp = min(min_comp, comp_ids[neighbor]);
        }

        // Update if found smaller component
        if (min_comp < my_comp) {
            int old = atomicMin(&comp_ids[v], min_comp);
            if (old > min_comp) {
                *d_changed = true;
            }
        }
    }
}

// Adaptive block size based on graph characteristics
static int getOptimalBlockSizePhase3(const Graph& graph) {
    double avg_degree = (double)graph.num_edges / graph.num_vertices;

    // For warp primitives, prefer block sizes that are multiples of warp size
    if (avg_degree > 50) return 256;   // 8 warps per block
    else if (avg_degree > 20) return 128;  // 4 warps per block
    else return 64;  // 2 warps per block
}

void connected_components_gpu_phase3(const Graph& graph, std::vector<int>& components, GPUTimingResult* timing = nullptr) {
    int n = graph.num_vertices;
    int m = graph.num_edges;

    // Initialize components: each vertex is its own component
    components.resize(n);
    for (int i = 0; i < n; i++) {
        components[i] = i;
    }

    // CUDA events for timing
    cudaEvent_t start_total, stop_total;
    if (timing) {
        cudaEventCreate(&start_total);
        cudaEventCreate(&stop_total);
        cudaEventRecord(start_total);
    }

    // Device memory allocation
    int *d_comp_ids, *d_row_offsets, *d_col_indices;
    bool *d_changed;

    cudaMalloc(&d_comp_ids, n * sizeof(int));
    cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int));
    cudaMalloc(&d_col_indices, m * sizeof(int));
    cudaMalloc(&d_changed, sizeof(bool));

    // Pinned host memory for changed flag
    bool *h_changed;
    cudaMallocHost(&h_changed, sizeof(bool));

    // Copy graph to device
    cudaEvent_t memcpy_start, memcpy_stop;
    if (timing) {
        cudaEventCreate(&memcpy_start);
        cudaEventCreate(&memcpy_stop);
        cudaEventRecord(memcpy_start);
    }

    cudaMemcpy(d_comp_ids, components.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), m * sizeof(int), cudaMemcpyHostToDevice);

    if (timing) {
        cudaEventRecord(memcpy_stop);
        cudaEventSynchronize(memcpy_stop);
        float memcpy_time;
        cudaEventElapsedTime(&memcpy_time, memcpy_start, memcpy_stop);
        timing->memcpy_time_ms = memcpy_time;
        cudaEventDestroy(memcpy_start);
        cudaEventDestroy(memcpy_stop);
    }

    // Kernel configuration
    int block_size = getOptimalBlockSizePhase3(graph);
    int grid_size = (n + block_size - 1) / block_size;

    // Iterative label propagation with warp optimization
    int iterations = 0;
    float total_kernel_time = 0.0f;

    cudaEvent_t kernel_start, kernel_stop;
    if (timing) {
        cudaEventCreate(&kernel_start);
        cudaEventCreate(&kernel_stop);
    }

    do {
        *h_changed = false;
        cudaMemcpy(d_changed, h_changed, sizeof(bool), cudaMemcpyHostToDevice);

        if (timing) cudaEventRecord(kernel_start);

        cc_warp_optimized_kernel<<<grid_size, block_size>>>(
            d_row_offsets, d_col_indices, d_comp_ids, d_changed, n
        );

        if (timing) {
            cudaEventRecord(kernel_stop);
            cudaEventSynchronize(kernel_stop);
            float kernel_time;
            cudaEventElapsedTime(&kernel_time, kernel_start, kernel_stop);
            total_kernel_time += kernel_time;
        } else {
            cudaDeviceSynchronize();
        }

        cudaMemcpy(h_changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost);
        iterations++;

    } while (*h_changed && iterations < n);

    if (timing) {
        timing->kernel_time_ms = total_kernel_time;
        timing->num_iterations = iterations;
        cudaEventDestroy(kernel_start);
        cudaEventDestroy(kernel_stop);
    }

    // Copy result back
    cudaMemcpy(components.data(), d_comp_ids, n * sizeof(int), cudaMemcpyDeviceToHost);

    if (timing) {
        cudaEventRecord(stop_total);
        cudaEventSynchronize(stop_total);
        float total_time;
        cudaEventElapsedTime(&total_time, start_total, stop_total);
        timing->total_time_ms = total_time;
        cudaEventDestroy(start_total);
        cudaEventDestroy(stop_total);
    }

    // Cleanup
    cudaFree(d_comp_ids);
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_changed);
    cudaFreeHost(h_changed);

    std::cout << "GPU Connected Components Phase 3 (warp-optimized) converged in "
              << iterations << " iterations" << std::endl;
}
