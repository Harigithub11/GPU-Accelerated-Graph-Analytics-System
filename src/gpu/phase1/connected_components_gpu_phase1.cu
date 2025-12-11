#include <iostream>
#include "../../core/graph.h"
#include "../kernels/device_utils.cuh"
#include <cuda_runtime.h>
#include <vector>

// Phase 1 Optimizations for Connected Components:
// 1. Fixed race condition with atomicMin
// 2. Device-side convergence check
// 3. Adaptive block sizing
// 4. Pinned host memory
// 5. CUDA events for timing

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_iterations;
};

__global__ void cc_kernel_phase1(const int* row_offsets, const int* col_indices,
                                  int* comp_ids, int V, int* d_changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) {
        int my_comp = comp_ids[v];
        int start = row_offsets[v];
        int end = row_offsets[v + 1];
        int min_comp = my_comp;

        // Find minimum component ID among neighbors
        for (int edge = start; edge < end; edge++) {
            int neighbor = col_indices[edge];
            int neighbor_comp = comp_ids[neighbor];
            if (neighbor_comp < min_comp) min_comp = neighbor_comp;
        }

        // Use atomicMin to safely update component ID
        if (min_comp < my_comp) {
            int old = atomicMin(&comp_ids[v], min_comp);
            if (old != min_comp) {
                atomicAdd(d_changed, 1);  // Device-side counter
            }
        }
    }
}

// Adaptive block size for Connected Components
int getOptimalBlockSizeCC(const Graph& graph) {
    double avg_degree = (double)graph.num_edges / graph.num_vertices;

    // CC is memory-bound, larger blocks help with coalescing
    if (avg_degree > 50) {
        return 512;  // High degree: maximize throughput
    } else if (avg_degree > 20) {
        return 256;  // Medium degree: balanced
    } else {
        return 256;  // Low degree: standard
    }
}

void connected_components_gpu_phase1(const Graph& graph, std::vector<int>& component_ids, GPUTimingResult* timing = nullptr) {
    int V = graph.num_vertices;
    int E = graph.num_edges;

    // CUDA events for timing
    cudaEvent_t start_total, stop_total, start_kernel, stop_kernel;
    if (timing) {
        cudaEventCreate(&start_total);
        cudaEventCreate(&stop_total);
        cudaEventCreate(&start_kernel);
        cudaEventCreate(&stop_kernel);
        cudaEventRecord(start_total);
    }

    int *d_row_offsets, *d_col_indices, *d_comp_ids, *d_changed;

    cudaMalloc(&d_row_offsets, sizeof(int) * (V + 1));
    cudaMalloc(&d_col_indices, sizeof(int) * E);
    cudaMalloc(&d_comp_ids, sizeof(int) * V);
    cudaMalloc(&d_changed, sizeof(int));  // Using int counter instead of bool

    // Use pinned host memory
    int* h_comp_ids;
    cudaMallocHost(&h_comp_ids, sizeof(int) * V);

    // Initialize component IDs
    for (int i = 0; i < V; i++) h_comp_ids[i] = i;

    // Copy data to device
    cudaEvent_t memcpy_start, memcpy_stop;
    if (timing) {
        cudaEventCreate(&memcpy_start);
        cudaEventCreate(&memcpy_stop);
        cudaEventRecord(memcpy_start);
    }

    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), sizeof(int) * (V + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), sizeof(int) * E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_comp_ids, h_comp_ids, sizeof(int) * V, cudaMemcpyHostToDevice);

    if (timing) {
        cudaEventRecord(memcpy_stop);
        cudaEventSynchronize(memcpy_stop);
        float memcpy_time;
        cudaEventElapsedTime(&memcpy_time, memcpy_start, memcpy_stop);
        timing->memcpy_time_ms = memcpy_time;
    }

    // Adaptive block size
    int blockSize = getOptimalBlockSizeCC(graph);
    int gridSize = (V + blockSize - 1) / blockSize;
    int iterations = 0;

    if (timing) cudaEventRecord(start_kernel);

    float total_kernel_time = 0.0f;
    int h_changed = 1;

    do {
        // Reset change counter on device
        cudaMemset(d_changed, 0, sizeof(int));

        cudaEvent_t kernel_start, kernel_stop;
        if (timing) {
            cudaEventCreate(&kernel_start);
            cudaEventCreate(&kernel_stop);
            cudaEventRecord(kernel_start);
        }

        cc_kernel_phase1<<<gridSize, blockSize>>>(d_row_offsets, d_col_indices, d_comp_ids, V, d_changed);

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

        // Check if any changes occurred
        cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost);
        iterations++;
    } while (h_changed > 0);

    if (timing) {
        cudaEventRecord(stop_kernel);
        cudaEventSynchronize(stop_kernel);
        timing->kernel_time_ms = total_kernel_time;
        timing->num_iterations = iterations;
    }

    // Copy result back using pinned memory
    cudaMemcpy(h_comp_ids, d_comp_ids, sizeof(int) * V, cudaMemcpyDeviceToHost);

    component_ids.resize(V);
    for (int i = 0; i < V; i++) component_ids[i] = h_comp_ids[i];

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
    cudaFree(d_comp_ids);
    cudaFree(d_changed);
    cudaFreeHost(h_comp_ids);

    std::cout << "GPU Connected Components Phase 1 converged in " << iterations << " iterations" << std::endl;
}
