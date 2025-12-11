#include <iostream>
#include "../core/graph.h"
#include <cuda_runtime.h>
#include <vector>
#include <limits>

// Helper for atomicMin on float
__device__ float atomicMinFloat(float* addr, float value) {
    int* address_as_int = (int*)addr;
    int old = *address_as_int, assumed;
    while (__int_as_float(old) > value) {
        assumed = old;
        old = atomicCAS(address_as_int, assumed, __float_as_int(value));
    }
    return __int_as_float(old);
}

// CUDA kernel for Bellman-Ford SSSP
__global__ void sssp_bellman_ford_kernel(const int* row_offsets, const int* col_indices, const float* edge_weights, float* distances, int V, bool* updated) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) {
        float dist_v = distances[v];
        if (dist_v < INFINITY) {
            int start = row_offsets[v];
            int end = row_offsets[v + 1];
            for (int edge = start; edge < end; edge++) {
                int neighbor = col_indices[edge];
                float weight = edge_weights[edge];
                float new_dist = dist_v + weight;
                float old = atomicMinFloat(&distances[neighbor], new_dist);
                if (new_dist < old) *updated = true;
            }
        }
    }
}

void sssp_gpu_cuda(const Graph& graph, int source, std::vector<float>& distances) {
    int V = graph.num_vertices;
    int E = graph.num_edges;
    const float INF = std::numeric_limits<float>::infinity();

    // Allocate device memory
    int *d_row_offsets, *d_col_indices;
    float *d_edge_weights, *d_distances;
    bool *d_updated, h_updated;

    cudaMalloc(&d_row_offsets, sizeof(int) * (V + 1));
    cudaMalloc(&d_col_indices, sizeof(int) * E);
    cudaMalloc(&d_edge_weights, sizeof(float) * E);
    cudaMalloc(&d_distances, sizeof(float) * V);
    cudaMalloc(&d_updated, sizeof(bool));

    // Copy graph data to device
    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), sizeof(int) * (V + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), sizeof(int) * E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_edge_weights, graph.edge_weights.data(), sizeof(float) * E, cudaMemcpyHostToDevice);

    // Initialize distances
    std::vector<float> h_distances(V, INF);
    h_distances[source] = 0.0f;
    cudaMemcpy(d_distances, h_distances.data(), sizeof(float) * V, cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (V + blockSize - 1) / blockSize;
    int iterations = 0;

    for (int iter = 0; iter < V - 1; iter++) {
        h_updated = false;
        cudaMemcpy(d_updated, &h_updated, sizeof(bool), cudaMemcpyHostToDevice);

        sssp_bellman_ford_kernel<<<gridSize, blockSize>>>(d_row_offsets, d_col_indices, d_edge_weights, d_distances, V, d_updated);
        cudaDeviceSynchronize();

        cudaMemcpy(&h_updated, d_updated, sizeof(bool), cudaMemcpyDeviceToHost);
        iterations++;
        if (!h_updated) break;
    }

    distances.resize(V);
    cudaMemcpy(distances.data(), d_distances, sizeof(float) * V, cudaMemcpyDeviceToHost);

    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_edge_weights);
    cudaFree(d_distances);
    cudaFree(d_updated);

    std::cout << "GPU SSSP converged in " << iterations << " iterations" << std::endl;
}

// Wrapper for compatibility with your project
void sssp_gpu_openacc(const Graph& graph, int source, std::vector<float>& distances) {
    distances.resize(graph.num_vertices);
    sssp_gpu_cuda(graph, source, distances);
}