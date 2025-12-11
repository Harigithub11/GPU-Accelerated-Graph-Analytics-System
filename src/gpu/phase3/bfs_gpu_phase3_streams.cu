#include "../../core/graph.h"
#include "../kernels/device_utils.cuh"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <iostream>

// Phase 3: CUDA Streams for Pipeline Parallelism
// Overlaps memory transfers with kernel execution across BFS levels
// Expected improvement: 20-30% by hiding memory latency

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_levels;
};

#define NUM_STREAMS 2  // Use 2 streams for ping-pong pattern

// Push kernel - same as Phase 3b with __restrict__
static __global__ void bfs_push_kernel_streams(
    const int* __restrict__ row_offsets,
    const int* __restrict__ col_indices,
    int* __restrict__ distances,
    const int* __restrict__ frontier_queue,
    int* __restrict__ next_flags,
    int frontier_size,
    int current_level
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < frontier_size) {
        int v = frontier_queue[idx];
        int edge_start = row_offsets[v];
        int edge_end = row_offsets[v+1];

        for (int e = edge_start; e < edge_end; e++) {
            int neighbor = col_indices[e];
            if (atomicCAS(&distances[neighbor], -1, current_level + 1) == -1) {
                next_flags[neighbor] = 1;
            }
        }
    }
}

void bfs_gpu_phase3_streams(const Graph& graph, int start_vertex, std::vector<int>& distances, GPUTimingResult* timing = nullptr) {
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

    // Create CUDA streams
    cudaStream_t streams[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; i++) {
        cudaStreamCreate(&streams[i]);
    }

    // Device memory allocation
    int *d_distances, *d_row_offsets, *d_col_indices;
    int *d_frontier_queue[NUM_STREAMS], *d_next_frontier_queue[NUM_STREAMS];
    int *d_flags[NUM_STREAMS], *d_next_flags[NUM_STREAMS];
    int *d_vertex_ids[NUM_STREAMS];
    int *d_frontier_size[NUM_STREAMS], *d_next_frontier_size[NUM_STREAMS];

    // Shared across streams
    cudaMalloc(&d_distances, n * sizeof(int));
    cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int));
    cudaMalloc(&d_col_indices, m * sizeof(int));

    // Per-stream allocations
    for (int i = 0; i < NUM_STREAMS; i++) {
        cudaMalloc(&d_frontier_queue[i], n * sizeof(int));
        cudaMalloc(&d_next_frontier_queue[i], n * sizeof(int));
        cudaMalloc(&d_flags[i], n * sizeof(int));
        cudaMalloc(&d_next_flags[i], n * sizeof(int));
        cudaMalloc(&d_vertex_ids[i], n * sizeof(int));
        cudaMalloc(&d_frontier_size[i], sizeof(int));
        cudaMalloc(&d_next_frontier_size[i], sizeof(int));
    }

    // Pinned host memory for async transfers
    int *h_frontier_size[NUM_STREAMS], *h_next_frontier_size[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; i++) {
        cudaMallocHost(&h_frontier_size[i], sizeof(int));
        cudaMallocHost(&h_next_frontier_size[i], sizeof(int));
    }

    // Copy graph to device (on default stream)
    cudaEvent_t memcpy_start, memcpy_stop;
    if (timing) {
        cudaEventCreate(&memcpy_start);
        cudaEventCreate(&memcpy_stop);
        cudaEventRecord(memcpy_start);
    }

    cudaMemcpy(d_distances, distances.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), m * sizeof(int), cudaMemcpyHostToDevice);

    // Initialize vertex IDs for all streams
    std::vector<int> vertex_ids(n);
    for (int i = 0; i < n; i++) vertex_ids[i] = i;
    for (int s = 0; s < NUM_STREAMS; s++) {
        cudaMemcpy(d_vertex_ids[s], vertex_ids.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    }

    if (timing) {
        cudaEventRecord(memcpy_stop);
        cudaEventSynchronize(memcpy_stop);
        float memcpy_time;
        cudaEventElapsedTime(&memcpy_time, memcpy_start, memcpy_stop);
        timing->memcpy_time_ms = memcpy_time;
        cudaEventDestroy(memcpy_start);
        cudaEventDestroy(memcpy_stop);
    }

    // Initialize first frontier (stream 0)
    cudaMemset(d_flags[0], 0, n * sizeof(int));
    int start_flag = 1;
    cudaMemcpy(d_flags[0] + start_vertex, &start_flag, sizeof(int), cudaMemcpyHostToDevice);

    // Allocate CUB temporary storage for each stream
    void *d_temp_storage[NUM_STREAMS];
    size_t temp_storage_bytes[NUM_STREAMS];

    for (int s = 0; s < NUM_STREAMS; s++) {
        d_temp_storage[s] = nullptr;
        temp_storage_bytes[s] = 0;
        cub::DeviceSelect::Flagged(d_temp_storage[s], temp_storage_bytes[s],
                                    d_vertex_ids[s], d_flags[s], d_frontier_queue[s],
                                    d_frontier_size[s], n);
        cudaMalloc(&d_temp_storage[s], temp_storage_bytes[s]);
    }

    // Compact initial frontier (stream 0)
    cub::DeviceSelect::Flagged(d_temp_storage[0], temp_storage_bytes[0],
                                d_vertex_ids[0], d_flags[0], d_frontier_queue[0],
                                d_frontier_size[0], n);
    cudaMemcpy(h_frontier_size[0], d_frontier_size[0], sizeof(int), cudaMemcpyDeviceToHost);

    int level = 0;
    float total_kernel_time = 0.0f;
    int current_frontier_size = *h_frontier_size[0];

    cudaEvent_t kernel_start[NUM_STREAMS], kernel_stop[NUM_STREAMS];
    if (timing) {
        for (int s = 0; s < NUM_STREAMS; s++) {
            cudaEventCreate(&kernel_start[s]);
            cudaEventCreate(&kernel_stop[s]);
        }
    }

    // Main BFS loop with stream pipelining
    while (current_frontier_size > 0) {
        int current_stream = level % NUM_STREAMS;

        cudaMemsetAsync(d_next_flags[current_stream], 0, n * sizeof(int), streams[current_stream]);

        if (timing) cudaEventRecord(kernel_start[current_stream], streams[current_stream]);

        // Launch kernel on current stream
        int block_size = 256;
        int grid_size = (current_frontier_size + block_size - 1) / block_size;

        bfs_push_kernel_streams<<<grid_size, block_size, 0, streams[current_stream]>>>(
            d_row_offsets, d_col_indices, d_distances,
            d_frontier_queue[current_stream], d_next_flags[current_stream],
            current_frontier_size, level
        );

        if (timing) {
            cudaEventRecord(kernel_stop[current_stream], streams[current_stream]);
        }

        // Compact next frontier on current stream
        cub::DeviceSelect::Flagged(d_temp_storage[current_stream], temp_storage_bytes[current_stream],
                                    d_vertex_ids[current_stream], d_next_flags[current_stream],
                                    d_next_frontier_queue[current_stream],
                                    d_next_frontier_size[current_stream], n,
                                    streams[current_stream]);

        // Async copy frontier size back (overlaps with next level's kernel if exists)
        cudaMemcpyAsync(h_next_frontier_size[current_stream],
                        d_next_frontier_size[current_stream],
                        sizeof(int), cudaMemcpyDeviceToHost, streams[current_stream]);

        // Synchronize current stream to get frontier size
        cudaStreamSynchronize(streams[current_stream]);

        if (timing) {
            float kernel_time;
            cudaEventElapsedTime(&kernel_time, kernel_start[current_stream], kernel_stop[current_stream]);
            total_kernel_time += kernel_time;
        }

        // Get next frontier size
        current_frontier_size = *h_next_frontier_size[current_stream];

        // Swap frontiers for next iteration
        int* temp_queue = d_frontier_queue[current_stream];
        d_frontier_queue[current_stream] = d_next_frontier_queue[current_stream];
        d_next_frontier_queue[current_stream] = temp_queue;

        int* temp_flags = d_flags[current_stream];
        d_flags[current_stream] = d_next_flags[current_stream];
        d_next_flags[current_stream] = temp_flags;

        level++;
    }

    // Synchronize all streams
    for (int s = 0; s < NUM_STREAMS; s++) {
        cudaStreamSynchronize(streams[s]);
    }

    if (timing) {
        timing->kernel_time_ms = total_kernel_time;
        timing->num_levels = level;
        for (int s = 0; s < NUM_STREAMS; s++) {
            cudaEventDestroy(kernel_start[s]);
            cudaEventDestroy(kernel_stop[s]);
        }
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

    for (int s = 0; s < NUM_STREAMS; s++) {
        cudaFree(d_frontier_queue[s]);
        cudaFree(d_next_frontier_queue[s]);
        cudaFree(d_flags[s]);
        cudaFree(d_next_flags[s]);
        cudaFree(d_vertex_ids[s]);
        cudaFree(d_frontier_size[s]);
        cudaFree(d_next_frontier_size[s]);
        cudaFree(d_temp_storage[s]);
        cudaFreeHost(h_frontier_size[s]);
        cudaFreeHost(h_next_frontier_size[s]);
        cudaStreamDestroy(streams[s]);
    }

    std::cout << "GPU BFS Phase 3 (CUDA Streams) completed in " << level << " levels" << std::endl;
}
