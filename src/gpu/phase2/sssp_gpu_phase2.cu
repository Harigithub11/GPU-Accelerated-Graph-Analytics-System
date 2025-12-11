#include <iostream>
#include "../../core/graph.h"
#include "../kernels/device_utils.cuh"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <limits>

// Phase 2 SSSP: Work queue optimization
// Only process vertices with updated distances instead of all vertices

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_iterations;
};

#define INF_DIST 1e30f

// SSSP kernel with work queue (only process active vertices)
static __global__ void sssp_work_queue_kernel(const int* row_offsets, const int* col_indices,
                                               const float* edge_weights, float* distances,
                                               const int* work_queue, int* next_flags,
                                               int queue_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < queue_size) {
        int v = work_queue[idx];  // Get vertex from work queue
        float dist_v = distances[v];

        if (dist_v < INF_DIST) {
            int start = row_offsets[v];
            int end = row_offsets[v + 1];

            for (int edge = start; edge < end; edge++) {
                int neighbor = col_indices[edge];
                float weight = edge_weights[edge];
                float new_dist = dist_v + weight;

                float old = atomicMinFloat(&distances[neighbor], new_dist);
                if (new_dist < old) {
                    next_flags[neighbor] = 1;  // Mark neighbor for next iteration
                }
            }
        }
    }
}

static int getOptimalBlockSizeSSP2(const Graph& graph) {
    double avg_degree = (double)graph.num_edges / graph.num_vertices;
    if (avg_degree > 50) return 256;
    else if (avg_degree > 20) return 128;
    else return 128;
}

void sssp_gpu_phase2(const Graph& graph, int source, std::vector<float>& distances, GPUTimingResult* timing = nullptr) {
    int V = graph.num_vertices;
    int E = graph.num_edges;
    const float INF = INF_DIST;

    cudaEvent_t start_total, stop_total;
    if (timing) {
        cudaEventCreate(&start_total);
        cudaEventCreate(&stop_total);
        cudaEventRecord(start_total);
    }

    // Allocate device memory
    int *d_row_offsets, *d_col_indices;
    float *d_edge_weights, *d_distances;
    int *d_work_queue, *d_next_work_queue;
    int *d_flags, *d_next_flags;
    int *d_vertex_ids;
    int *d_queue_size, *d_next_queue_size;

    cudaMalloc(&d_row_offsets, sizeof(int) * (V + 1));
    cudaMalloc(&d_col_indices, sizeof(int) * E);
    cudaMalloc(&d_edge_weights, sizeof(float) * E);
    cudaMalloc(&d_distances, sizeof(float) * V);
    cudaMalloc(&d_work_queue, sizeof(int) * V);
    cudaMalloc(&d_next_work_queue, sizeof(int) * V);
    cudaMalloc(&d_flags, sizeof(int) * V);
    cudaMalloc(&d_next_flags, sizeof(int) * V);
    cudaMalloc(&d_vertex_ids, sizeof(int) * V);
    cudaMalloc(&d_queue_size, sizeof(int));
    cudaMalloc(&d_next_queue_size, sizeof(int));

    // Pinned host memory
    float* h_distances;
    int *h_queue_size, *h_next_queue_size;
    cudaMallocHost(&h_distances, sizeof(float) * V);
    cudaMallocHost(&h_queue_size, sizeof(int));
    cudaMallocHost(&h_next_queue_size, sizeof(int));

    // Initialize distances
    for (int i = 0; i < V; i++) h_distances[i] = INF;
    h_distances[source] = 0.0f;

    // Vertex IDs for CUB
    std::vector<int> vertex_ids(V);
    for (int i = 0; i < V; i++) vertex_ids[i] = i;

    // Copy to device
    cudaEvent_t memcpy_start, memcpy_stop;
    if (timing) {
        cudaEventCreate(&memcpy_start);
        cudaEventCreate(&memcpy_stop);
        cudaEventRecord(memcpy_start);
    }

    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), sizeof(int) * (V + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), sizeof(int) * E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_edge_weights, graph.edge_weights.data(), sizeof(float) * E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_distances, h_distances, sizeof(float) * V, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vertex_ids, vertex_ids.data(), sizeof(int) * V, cudaMemcpyHostToDevice);

    // Initialize work queue with source
    cudaMemset(d_flags, 0, sizeof(int) * V);
    int flag = 1;
    cudaMemcpy(d_flags + source, &flag, sizeof(int), cudaMemcpyHostToDevice);

    if (timing) {
        cudaEventRecord(memcpy_stop);
        cudaEventSynchronize(memcpy_stop);
        float memcpy_time;
        cudaEventElapsedTime(&memcpy_time, memcpy_start, memcpy_stop);
        timing->memcpy_time_ms = memcpy_time;
        cudaEventDestroy(memcpy_start);
        cudaEventDestroy(memcpy_stop);
    }

    // CUB temporary storage
    void *d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes,
                                d_vertex_ids, d_flags, d_work_queue, d_queue_size, V);
    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    // Compact initial queue
    cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes,
                                d_vertex_ids, d_flags, d_work_queue, d_queue_size, V);
    cudaMemcpy(h_queue_size, d_queue_size, sizeof(int), cudaMemcpyDeviceToHost);

    int blockSize = getOptimalBlockSizeSSP2(graph);
    int iterations = 0;
    float total_kernel_time = 0.0f;

    cudaEvent_t kernel_start, kernel_stop;
    if (timing) {
        cudaEventCreate(&kernel_start);
        cudaEventCreate(&kernel_stop);
    }

    // Main SSSP loop with work queue
    while (*h_queue_size > 0 && iterations < V) {
        cudaMemset(d_next_flags, 0, sizeof(int) * V);

        int gridSize = (*h_queue_size + blockSize - 1) / blockSize;

        if (timing) cudaEventRecord(kernel_start);

        sssp_work_queue_kernel<<<gridSize, blockSize>>>(
            d_row_offsets, d_col_indices, d_edge_weights, d_distances,
            d_work_queue, d_next_flags, *h_queue_size);

        if (timing) {
            cudaEventRecord(kernel_stop);
            cudaEventSynchronize(kernel_stop);
            float kernel_time;
            cudaEventElapsedTime(&kernel_time, kernel_start, kernel_stop);
            total_kernel_time += kernel_time;
        } else {
            cudaDeviceSynchronize();
        }

        // Compact next work queue
        cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes,
                                    d_vertex_ids, d_next_flags, d_next_work_queue,
                                    d_next_queue_size, V);

        cudaMemcpy(h_next_queue_size, d_next_queue_size, sizeof(int), cudaMemcpyDeviceToHost);

        // Swap queues
        int* temp_queue = d_work_queue;
        d_work_queue = d_next_work_queue;
        d_next_work_queue = temp_queue;

        int* temp_size = h_queue_size;
        h_queue_size = h_next_queue_size;
        h_next_queue_size = temp_size;

        iterations++;
    }

    if (timing) {
        timing->kernel_time_ms = total_kernel_time;
        timing->num_iterations = iterations;
        cudaEventDestroy(kernel_start);
        cudaEventDestroy(kernel_stop);
    }

    // Copy result back
    cudaMemcpy(h_distances, d_distances, sizeof(float) * V, cudaMemcpyDeviceToHost);

    distances.resize(V);
    for (int i = 0; i < V; i++) distances[i] = h_distances[i];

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
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_edge_weights);
    cudaFree(d_distances);
    cudaFree(d_work_queue);
    cudaFree(d_next_work_queue);
    cudaFree(d_flags);
    cudaFree(d_next_flags);
    cudaFree(d_vertex_ids);
    cudaFree(d_queue_size);
    cudaFree(d_next_queue_size);
    cudaFree(d_temp_storage);
    cudaFreeHost(h_distances);
    cudaFreeHost(h_queue_size);
    cudaFreeHost(h_next_queue_size);

    std::cout << "GPU SSSP Phase 2 (work queue) converged in " << iterations << " iterations" << std::endl;
}
