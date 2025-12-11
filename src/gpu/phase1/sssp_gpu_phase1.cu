#include <iostream>
#include "../../core/graph.h"
#include "../kernels/device_utils.cuh"
#include <cuda_runtime.h>
#include <vector>
#include <limits>

// Phase 1 Optimizations for SSSP:
// 1. Device-side convergence check (eliminates per-iteration host-device transfers)
// 2. Adaptive block sizing
// 3. Pinned host memory
// 4. CUDA events for accurate timing
// 5. Early termination with device-side flag

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_iterations;
};

#define INF_DIST 1e30f

// Bellman-Ford kernel with device-side update tracking
__global__ void sssp_bellman_ford_kernel_phase1(const int* row_offsets, const int* col_indices,
                                                 const float* edge_weights, float* distances,
                                                 int V, int* d_updated) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) {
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
                    atomicAdd(d_updated, 1);  // Device-side counter instead of bool
                }
            }
        }
    }
}

// Adaptive block size selection based on graph properties
int getOptimalBlockSizeSSP(const Graph& graph) {
    double avg_degree = (double)graph.num_edges / graph.num_vertices;

    // SSSP benefits from smaller blocks due to complex atomic operations
    if (avg_degree > 50) {
        return 256;  // High degree: balance between parallelism and register pressure
    } else if (avg_degree > 20) {
        return 128;  // Medium degree: reduce atomic contention
    } else {
        return 128;  // Low degree: maximize registers per thread
    }
}

void sssp_gpu_phase1(const Graph& graph, int source, std::vector<float>& distances, GPUTimingResult* timing = nullptr) {
    int V = graph.num_vertices;
    int E = graph.num_edges;
    const float INF = INF_DIST;

    // CUDA events for timing
    cudaEvent_t start_total, stop_total, start_kernel, stop_kernel;
    if (timing) {
        cudaEventCreate(&start_total);
        cudaEventCreate(&stop_total);
        cudaEventCreate(&start_kernel);
        cudaEventCreate(&stop_kernel);
        cudaEventRecord(start_total);
    }

    // Allocate device memory
    int *d_row_offsets, *d_col_indices, *d_updated;
    float *d_edge_weights, *d_distances;

    cudaMalloc(&d_row_offsets, sizeof(int) * (V + 1));
    cudaMalloc(&d_col_indices, sizeof(int) * E);
    cudaMalloc(&d_edge_weights, sizeof(float) * E);
    cudaMalloc(&d_distances, sizeof(float) * V);
    cudaMalloc(&d_updated, sizeof(int));  // Using int counter instead of bool

    // Use pinned host memory for distances
    float* h_distances;
    cudaMallocHost(&h_distances, sizeof(float) * V);

    // Initialize distances
    for (int i = 0; i < V; i++) h_distances[i] = INF;
    h_distances[source] = 0.0f;

    // Copy graph data to device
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

    if (timing) {
        cudaEventRecord(memcpy_stop);
        cudaEventSynchronize(memcpy_stop);
        float memcpy_time;
        cudaEventElapsedTime(&memcpy_time, memcpy_start, memcpy_stop);
        timing->memcpy_time_ms = memcpy_time;
    }

    // Adaptive block size
    int blockSize = getOptimalBlockSizeSSP(graph);
    int gridSize = (V + blockSize - 1) / blockSize;
    int iterations = 0;

    if (timing) cudaEventRecord(start_kernel);

    float total_kernel_time = 0.0f;
    int h_updated = 1;

    for (int iter = 0; iter < V - 1 && h_updated > 0; iter++) {
        // Reset update counter on device (no host transfer)
        cudaMemset(d_updated, 0, sizeof(int));

        cudaEvent_t kernel_start, kernel_stop;
        if (timing) {
            cudaEventCreate(&kernel_start);
            cudaEventCreate(&kernel_stop);
            cudaEventRecord(kernel_start);
        }

        sssp_bellman_ford_kernel_phase1<<<gridSize, blockSize>>>(
            d_row_offsets, d_col_indices, d_edge_weights, d_distances, V, d_updated);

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

        // Check if any updates occurred (single int transfer)
        cudaMemcpy(&h_updated, d_updated, sizeof(int), cudaMemcpyDeviceToHost);
        iterations++;
    }

    if (timing) {
        cudaEventRecord(stop_kernel);
        cudaEventSynchronize(stop_kernel);
        timing->kernel_time_ms = total_kernel_time;
        timing->num_iterations = iterations;
    }

    // Copy result back using pinned memory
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
        cudaEventDestroy(start_kernel);
        cudaEventDestroy(stop_kernel);
        cudaEventDestroy(memcpy_start);
        cudaEventDestroy(memcpy_stop);
    }

    // Cleanup
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_edge_weights);
    cudaFree(d_distances);
    cudaFree(d_updated);
    cudaFreeHost(h_distances);

    std::cout << "GPU SSSP Phase 1 converged in " << iterations << " iterations" << std::endl;
}
