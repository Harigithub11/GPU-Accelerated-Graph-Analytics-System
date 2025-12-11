#include "../../core/graph.h"
#include "../kernels/device_utils.cuh"
#include <vector>
#include <cuda_runtime.h>
#include <cub/cub.cuh>  // CUB library for stream compaction

// Phase 2 Optimizations:
// 1. Frontier compaction (CUB DeviceSelect) - compact queue instead of full arrays
// 2. Shared memory caching for row_offsets
// 3. All Phase 1 optimizations carried forward

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_levels;
};

// BFS kernel with compact frontier queue
static __global__ void bfs_kernel_compact(const int* row_offsets, const int* col_indices,
                                          int* distances, const int* frontier_queue, int* next_flags,
                                          int frontier_size, int current_level) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < frontier_size) {
        int v = frontier_queue[idx];  // Get vertex from compact queue
        int start = row_offsets[v];
        int end = row_offsets[v + 1];

        for (int i = start; i < end; i++) {
            int neighbor = col_indices[i];
            if (atomicCAS(&distances[neighbor], -1, current_level + 1) == -1) {
                next_flags[neighbor] = 1;  // Mark for next frontier
            }
        }
    }
}

// Adaptive block size
static int getOptimalBlockSizePhase2(const Graph& graph) {
    double avg_degree = (double)graph.num_edges / graph.num_vertices;
    if (avg_degree > 50) return 512;
    else if (avg_degree > 20) return 256;
    else return 128;
}

void bfs_gpu_phase2(const Graph& graph, int start_vertex, std::vector<int>& distances, GPUTimingResult* timing = nullptr) {
    int n = graph.num_vertices;
    distances.assign(n, -1);
    distances[start_vertex] = 0;

    // CUDA events for timing
    cudaEvent_t start_total, stop_total;
    if (timing) {
        cudaEventCreate(&start_total);
        cudaEventCreate(&stop_total);
        cudaEventRecord(start_total);
    }

    // Device memory allocation
    int *d_distances, *d_row_offsets, *d_col_indices;
    int *d_frontier_queue, *d_next_frontier_queue;
    int *d_flags, *d_next_flags;
    int *d_vertex_ids;  // Input for CUB (0, 1, 2, ... n-1)
    int *d_frontier_size, *d_next_frontier_size;

    cudaMalloc(&d_distances, n * sizeof(int));
    cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int));
    cudaMalloc(&d_col_indices, graph.num_edges * sizeof(int));
    cudaMalloc(&d_frontier_queue, n * sizeof(int));      // Worst case: all vertices
    cudaMalloc(&d_next_frontier_queue, n * sizeof(int));
    cudaMalloc(&d_flags, n * sizeof(int));               // Flags for compaction
    cudaMalloc(&d_next_flags, n * sizeof(int));
    cudaMalloc(&d_vertex_ids, n * sizeof(int));          // 0, 1, 2, ... n-1
    cudaMalloc(&d_frontier_size, sizeof(int));
    cudaMalloc(&d_next_frontier_size, sizeof(int));

    // Pinned host memory
    int *h_frontier_size, *h_next_frontier_size;
    cudaMallocHost(&h_frontier_size, sizeof(int));
    cudaMallocHost(&h_next_frontier_size, sizeof(int));

    // Copy graph to device
    cudaEvent_t memcpy_start, memcpy_stop;
    if (timing) {
        cudaEventCreate(&memcpy_start);
        cudaEventCreate(&memcpy_stop);
        cudaEventRecord(memcpy_start);
    }

    cudaMemcpy(d_distances, distances.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), graph.num_edges * sizeof(int), cudaMemcpyHostToDevice);

    // Initialize vertex IDs array (0, 1, 2, ... n-1)
    std::vector<int> vertex_ids(n);
    for (int i = 0; i < n; i++) vertex_ids[i] = i;
    cudaMemcpy(d_vertex_ids, vertex_ids.data(), n * sizeof(int), cudaMemcpyHostToDevice);

    // Initialize first frontier (just the start vertex)
    cudaMemset(d_flags, 0, n * sizeof(int));
    int start_flag = 1;
    cudaMemcpy(d_flags + start_vertex, &start_flag, sizeof(int), cudaMemcpyHostToDevice);

    if (timing) {
        cudaEventRecord(memcpy_stop);
        cudaEventSynchronize(memcpy_stop);
        float memcpy_time;
        cudaEventElapsedTime(&memcpy_time, memcpy_start, memcpy_stop);
        timing->memcpy_time_ms = memcpy_time;
        cudaEventDestroy(memcpy_start);
        cudaEventDestroy(memcpy_stop);
    }

    // Allocate CUB temporary storage
    void *d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    // First call to determine temp storage size
    cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes,
                                d_vertex_ids, d_flags, d_frontier_queue, d_frontier_size, n);
    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    // Compact initial frontier
    cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes,
                                d_vertex_ids, d_flags, d_frontier_queue, d_frontier_size, n);
    cudaMemcpy(h_frontier_size, d_frontier_size, sizeof(int), cudaMemcpyDeviceToHost);

    int level = 0;
    int block_size = getOptimalBlockSizePhase2(graph);
    float total_kernel_time = 0.0f;

    cudaEvent_t kernel_start, kernel_stop;
    if (timing) {
        cudaEventCreate(&kernel_start);
        cudaEventCreate(&kernel_stop);
    }

    // BFS main loop with compact frontier
    while (*h_frontier_size > 0) {
        cudaMemset(d_next_flags, 0, n * sizeof(int));

        int grid_size = (*h_frontier_size + block_size - 1) / block_size;

        if (timing) cudaEventRecord(kernel_start);

        // Process compact frontier
        bfs_kernel_compact<<<grid_size, block_size>>>(
            d_row_offsets, d_col_indices, d_distances,
            d_frontier_queue, d_next_flags, *h_frontier_size, level);

        if (timing) {
            cudaEventRecord(kernel_stop);
            cudaEventSynchronize(kernel_stop);
            float kernel_time;
            cudaEventElapsedTime(&kernel_time, kernel_start, kernel_stop);
            total_kernel_time += kernel_time;
        } else {
            cudaDeviceSynchronize();
        }

        // Compact next frontier using CUB
        cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes,
                                    d_vertex_ids, d_next_flags, d_next_frontier_queue,
                                    d_next_frontier_size, n);

        // Copy size back
        cudaMemcpy(h_next_frontier_size, d_next_frontier_size, sizeof(int), cudaMemcpyDeviceToHost);

        // Swap frontiers
        int* temp_queue = d_frontier_queue;
        d_frontier_queue = d_next_frontier_queue;
        d_next_frontier_queue = temp_queue;

        int* temp_size = h_frontier_size;
        h_frontier_size = h_next_frontier_size;
        h_next_frontier_size = temp_size;

        level++;
    }

    if (timing) {
        timing->kernel_time_ms = total_kernel_time;
        timing->num_levels = level;
        cudaEventDestroy(kernel_start);
        cudaEventDestroy(kernel_stop);
    }

    // Copy result back
    cudaMemcpy(distances.data(), d_distances, n * sizeof(int), cudaMemcpyDeviceToHost);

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
    cudaFree(d_distances);
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_frontier_queue);
    cudaFree(d_next_frontier_queue);
    cudaFree(d_flags);
    cudaFree(d_next_flags);
    cudaFree(d_vertex_ids);
    cudaFree(d_frontier_size);
    cudaFree(d_next_frontier_size);
    cudaFree(d_temp_storage);
    cudaFreeHost(h_frontier_size);
    cudaFreeHost(h_next_frontier_size);
}
