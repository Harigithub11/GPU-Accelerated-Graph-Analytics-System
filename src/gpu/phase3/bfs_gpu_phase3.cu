#include "../../core/graph.h"
#include "../kernels/device_utils.cuh"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <iostream>

// Phase 3: Direction-Optimizing BFS
// Dynamically switches between push (top-down) and pull (bottom-up) traversal
// Based on frontier size and graph characteristics

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_levels;
    int num_push_iterations;
    int num_pull_iterations;
};

// Push kernel (top-down): Process vertices in frontier, push to neighbors
static __global__ void bfs_push_kernel(
    const int* row_offsets, const int* col_indices,
    int* distances, const int* frontier_queue,
    int* next_flags, int frontier_size, int current_level
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < frontier_size) {
        int v = frontier_queue[idx];

        // Process all neighbors of v
        for (int i = row_offsets[v]; i < row_offsets[v+1]; i++) {
            int neighbor = col_indices[i];
            if (atomicCAS(&distances[neighbor], -1, current_level + 1) == -1) {
                next_flags[neighbor] = 1;
            }
        }
    }
}

// Pull kernel (bottom-up): Process unvisited vertices, pull from neighbors
static __global__ void bfs_pull_kernel(
    const int* row_offsets, const int* col_indices,
    int* distances, int num_vertices, int current_level, int* next_flags
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v < num_vertices && distances[v] == -1) {  // Unvisited vertex
        // Check if any neighbor is at current level (in current frontier)
        for (int i = row_offsets[v]; i < row_offsets[v+1]; i++) {
            int neighbor = col_indices[i];
            if (distances[neighbor] == current_level) {
                // Found a neighbor in current level, visit this vertex
                distances[v] = current_level + 1;
                next_flags[v] = 1;
                break;  // No need to check other neighbors
            }
        }
    }
}

// Adaptive block size based on operation type
static int getOptimalBlockSizePhase3(const Graph& graph, bool is_push) {
    double avg_degree = (double)graph.num_edges / graph.num_vertices;

    if (is_push) {
        // Push phase: More work per thread (processing edges)
        if (avg_degree > 50) return 256;
        else if (avg_degree > 20) return 128;
        else return 64;
    } else {
        // Pull phase: Less work per thread (checking neighbors)
        return 512;  // Maximize parallelism
    }
}

void bfs_gpu_phase3(const Graph& graph, int start_vertex, std::vector<int>& distances, GPUTimingResult* timing = nullptr) {
    int n = graph.num_vertices;
    int m = graph.num_edges;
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
    int *d_transpose_row_offsets, *d_transpose_col_indices;  // For pull phase
    int *d_frontier_queue, *d_next_frontier_queue;
    int *d_flags, *d_next_flags;
    int *d_vertex_ids;
    int *d_frontier_size, *d_next_frontier_size;
    int *d_unvisited_count;

    cudaMalloc(&d_distances, n * sizeof(int));
    cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int));
    cudaMalloc(&d_col_indices, m * sizeof(int));
    cudaMalloc(&d_transpose_row_offsets, (n + 1) * sizeof(int));
    cudaMalloc(&d_transpose_col_indices, m * sizeof(int));
    cudaMalloc(&d_frontier_queue, n * sizeof(int));
    cudaMalloc(&d_next_frontier_queue, n * sizeof(int));
    cudaMalloc(&d_flags, n * sizeof(int));
    cudaMalloc(&d_next_flags, n * sizeof(int));
    cudaMalloc(&d_vertex_ids, n * sizeof(int));
    cudaMalloc(&d_frontier_size, sizeof(int));
    cudaMalloc(&d_next_frontier_size, sizeof(int));
    cudaMalloc(&d_unvisited_count, sizeof(int));

    // Pinned host memory
    int *h_frontier_size, *h_next_frontier_size, *h_unvisited_count;
    cudaMallocHost(&h_frontier_size, sizeof(int));
    cudaMallocHost(&h_next_frontier_size, sizeof(int));
    cudaMallocHost(&h_unvisited_count, sizeof(int));

    // Copy graph to device
    cudaEvent_t memcpy_start, memcpy_stop;
    if (timing) {
        cudaEventCreate(&memcpy_start);
        cudaEventCreate(&memcpy_stop);
        cudaEventRecord(memcpy_start);
    }

    cudaMemcpy(d_distances, distances.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), m * sizeof(int), cudaMemcpyHostToDevice);

    // Copy transpose graph for pull phase
    if (graph.has_transpose) {
        cudaMemcpy(d_transpose_row_offsets, graph.transpose_row_offsets.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_transpose_col_indices, graph.transpose_col_indices.data(), m * sizeof(int), cudaMemcpyHostToDevice);
    }

    // Initialize vertex IDs
    std::vector<int> vertex_ids(n);
    for (int i = 0; i < n; i++) vertex_ids[i] = i;
    cudaMemcpy(d_vertex_ids, vertex_ids.data(), n * sizeof(int), cudaMemcpyHostToDevice);

    // Initialize first frontier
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

    cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes,
                                d_vertex_ids, d_flags, d_frontier_queue, d_frontier_size, n);
    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    // Compact initial frontier
    cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes,
                                d_vertex_ids, d_flags, d_frontier_queue, d_frontier_size, n);
    cudaMemcpy(h_frontier_size, d_frontier_size, sizeof(int), cudaMemcpyDeviceToHost);

    int level = 0;
    float total_kernel_time = 0.0f;
    int push_count = 0, pull_count = 0;

    cudaEvent_t kernel_start, kernel_stop;
    if (timing) {
        cudaEventCreate(&kernel_start);
        cudaEventCreate(&kernel_stop);
    }

    // Count initial unvisited vertices
    *h_unvisited_count = n - 1;  // All except source

    // Main BFS loop with direction optimization
    while (*h_frontier_size > 0) {
        cudaMemset(d_next_flags, 0, n * sizeof(int));

        // Direction selection heuristic
        // Use pull (bottom-up) when:
        // 1. Frontier is large (>20% of remaining unvisited vertices)
        // 2. Many unvisited vertices remain
        // 3. Transpose graph is available
        double frontier_ratio = (double)(*h_frontier_size) / (*h_unvisited_count + 1);
        bool use_pull = graph.has_transpose && (frontier_ratio > 0.20) && (*h_unvisited_count > n * 0.3);

        if (timing) cudaEventRecord(kernel_start);

        if (use_pull) {
            // Pull phase (bottom-up) - use transpose graph (incoming edges)
            int block_size = getOptimalBlockSizePhase3(graph, false);
            int grid_size = (n + block_size - 1) / block_size;

            bfs_pull_kernel<<<grid_size, block_size>>>(
                d_transpose_row_offsets, d_transpose_col_indices, d_distances,
                n, level, d_next_flags
            );
            pull_count++;
        } else {
            // Push phase (top-down)
            int block_size = getOptimalBlockSizePhase3(graph, true);
            int grid_size = (*h_frontier_size + block_size - 1) / block_size;

            bfs_push_kernel<<<grid_size, block_size>>>(
                d_row_offsets, d_col_indices, d_distances,
                d_frontier_queue, d_next_flags, *h_frontier_size, level
            );
            push_count++;
        }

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

        cudaMemcpy(h_next_frontier_size, d_next_frontier_size, sizeof(int), cudaMemcpyDeviceToHost);

        // Update unvisited count
        *h_unvisited_count -= *h_next_frontier_size;

        // Swap frontiers
        int* temp_queue = d_frontier_queue;
        d_frontier_queue = d_next_frontier_queue;
        d_next_frontier_queue = temp_queue;

        int* temp_flags = d_flags;
        d_flags = d_next_flags;
        d_next_flags = temp_flags;

        int* temp_size = h_frontier_size;
        h_frontier_size = h_next_frontier_size;
        h_next_frontier_size = temp_size;

        level++;
    }

    if (timing) {
        timing->kernel_time_ms = total_kernel_time;
        timing->num_levels = level;
        timing->num_push_iterations = push_count;
        timing->num_pull_iterations = pull_count;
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
    cudaFree(d_transpose_row_offsets);
    cudaFree(d_transpose_col_indices);
    cudaFree(d_frontier_queue);
    cudaFree(d_next_frontier_queue);
    cudaFree(d_flags);
    cudaFree(d_next_flags);
    cudaFree(d_vertex_ids);
    cudaFree(d_frontier_size);
    cudaFree(d_next_frontier_size);
    cudaFree(d_unvisited_count);
    cudaFree(d_temp_storage);
    cudaFreeHost(h_frontier_size);
    cudaFreeHost(h_next_frontier_size);
    cudaFreeHost(h_unvisited_count);

    std::cout << "GPU BFS Phase 3 (direction-optimized) completed in " << level << " levels "
              << "(Push: " << push_count << ", Pull: " << pull_count << ")" << std::endl;
}
