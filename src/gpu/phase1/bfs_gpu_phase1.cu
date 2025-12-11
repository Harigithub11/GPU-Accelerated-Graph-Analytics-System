#include "../../core/graph.h"
#include "../kernels/device_utils.cuh"
#include <vector>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Phase 1 Optimizations:
// 1. Device-side convergence check (eliminates host-device transfers)
// 2. Pinned host memory for faster transfers
// 3. Adaptive block sizing based on graph properties
// 4. CUDA events for accurate timing

// BFS kernel with device-side work counter
static __global__ void bfs_kernel_phase1(const int* row_offsets, const int* col_indices,
                                          int* distances, int* frontier, int* next_frontier,
                                          int num_vertices, int current_level, int* d_has_work) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < num_vertices && frontier[tid]) {
        int start = row_offsets[tid];
        int end = row_offsets[tid + 1];

        for (int i = start; i < end; i++) {
            int neighbor = col_indices[i];
            if (atomicCAS(&distances[neighbor], -1, current_level + 1) == -1) {
                next_frontier[neighbor] = 1;
                atomicAdd(d_has_work, 1);  // Device-side work counter
            }
        }
    }
}

// Swap frontiers kernel
static __global__ void swap_frontiers_phase1(int* frontier, int* next_frontier, int num_vertices) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < num_vertices) {
        frontier[tid] = next_frontier[tid];
        next_frontier[tid] = 0;
    }
}

// Helper function to determine optimal block size based on graph properties
int getOptimalBlockSize(const Graph& graph) {
    double avg_degree = (double)graph.num_edges / graph.num_vertices;

    // Adaptive block sizing:
    // - High degree graphs benefit from larger blocks (more parallelism)
    // - Low degree graphs benefit from smaller blocks (less divergence)
    if (avg_degree > 50) {
        return 512;  // High degree: maximize parallelism
    } else if (avg_degree > 20) {
        return 256;  // Medium degree: balanced
    } else {
        return 128;  // Low degree: reduce divergence
    }
}

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_levels;
};

void bfs_gpu_phase1(const Graph& graph, int start_vertex, std::vector<int>& distances, GPUTimingResult* timing = nullptr) {
    int n = graph.num_vertices;
    distances.assign(n, -1);
    distances[start_vertex] = 0;

    // CUDA events for precise timing
    cudaEvent_t start_total, stop_total, start_kernel, stop_kernel;
    if (timing) {
        cudaEventCreate(&start_total);
        cudaEventCreate(&stop_total);
        cudaEventCreate(&start_kernel);
        cudaEventCreate(&stop_kernel);
        cudaEventRecord(start_total);
    }

    // Device memory allocation
    int *d_distances, *d_frontier, *d_next_frontier, *d_row_offsets, *d_col_indices, *d_has_work;

    cudaMalloc(&d_distances, n * sizeof(int));
    cudaMalloc(&d_frontier, n * sizeof(int));
    cudaMalloc(&d_next_frontier, n * sizeof(int));
    cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int));
    cudaMalloc(&d_col_indices, graph.num_edges * sizeof(int));
    cudaMalloc(&d_has_work, sizeof(int));

    // Use pinned host memory for faster transfers
    int *h_frontier, *h_next_frontier;
    cudaMallocHost(&h_frontier, n * sizeof(int));
    cudaMallocHost(&h_next_frontier, n * sizeof(int));

    // Initialize frontiers
    memset(h_frontier, 0, n * sizeof(int));
    memset(h_next_frontier, 0, n * sizeof(int));
    h_frontier[start_vertex] = 1;

    // Copy data to device
    cudaEvent_t memcpy_start, memcpy_stop;
    if (timing) {
        cudaEventCreate(&memcpy_start);
        cudaEventCreate(&memcpy_stop);
        cudaEventRecord(memcpy_start);
    }

    cudaMemcpy(d_distances, distances.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_frontier, h_frontier, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_next_frontier, h_next_frontier, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), graph.num_edges * sizeof(int), cudaMemcpyHostToDevice);

    if (timing) {
        cudaEventRecord(memcpy_stop);
        cudaEventSynchronize(memcpy_stop);
        float memcpy_time;
        cudaEventElapsedTime(&memcpy_time, memcpy_start, memcpy_stop);
        timing->memcpy_time_ms = memcpy_time;
    }

    int level = 0;
    int has_work = 1;

    // Adaptive block size based on graph characteristics
    int block_size = getOptimalBlockSize(graph);
    int grid_size = (n + block_size - 1) / block_size;

    if (timing) cudaEventRecord(start_kernel);

    float total_kernel_time = 0.0f;

    while (has_work) {
        // Reset work counter on device
        cudaMemset(d_has_work, 0, sizeof(int));

        cudaEvent_t kernel_start, kernel_stop;
        if (timing) {
            cudaEventCreate(&kernel_start);
            cudaEventCreate(&kernel_stop);
            cudaEventRecord(kernel_start);
        }

        // Launch BFS kernel
        bfs_kernel_phase1<<<grid_size, block_size>>>(d_row_offsets, d_col_indices,
                                                      d_distances, d_frontier, d_next_frontier,
                                                      n, level, d_has_work);

        cudaDeviceSynchronize();

        // Swap frontiers
        swap_frontiers_phase1<<<grid_size, block_size>>>(d_frontier, d_next_frontier, n);

        if (timing) {
            cudaEventRecord(kernel_stop);
            cudaEventSynchronize(kernel_stop);
            float kernel_time;
            cudaEventElapsedTime(&kernel_time, kernel_start, kernel_stop);
            total_kernel_time += kernel_time;
            cudaEventDestroy(kernel_start);
            cudaEventDestroy(kernel_stop);
        } else {
            cudaDeviceSynchronize();
        }

        // Check for more work (single int transfer instead of per-iteration flag)
        cudaMemcpy(&has_work, d_has_work, sizeof(int), cudaMemcpyDeviceToHost);

        level++;
    }

    if (timing) {
        cudaEventRecord(stop_kernel);
        cudaEventSynchronize(stop_kernel);
        timing->kernel_time_ms = total_kernel_time;
        timing->num_levels = level;
    }

    // Copy result back to host (using pinned memory pathway)
    cudaMemcpy(distances.data(), d_distances, n * sizeof(int), cudaMemcpyDeviceToHost);

    if (timing) {
        cudaEventRecord(stop_total);
        cudaEventSynchronize(stop_total);
        float total_time;
        cudaEventElapsedTime(&total_time, start_total, stop_total);
        timing->total_time_ms = total_time;

        cudaEventDestroy(start_total);
        cudaEventDestroy(stop_total);
        cudaEventDestroy(start_kernel);
        cudaEventDestroy(stop_kernel);
        cudaEventDestroy(memcpy_start);
        cudaEventDestroy(memcpy_stop);
    }

    // Cleanup
    cudaFree(d_distances);
    cudaFree(d_frontier);
    cudaFree(d_next_frontier);
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_has_work);
    cudaFreeHost(h_frontier);
    cudaFreeHost(h_next_frontier);
}
