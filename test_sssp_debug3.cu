#include "src/core/graph.h"
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "src/gpu/kernels/device_utils.cuh"

#define INF_DIST 1e30f

__global__ void sssp_bellman_ford_kernel_debug(const int* row_offsets, const int* col_indices,
                                                 const float* edge_weights, float* distances,
                                                 int V, int* d_updated, int* d_relaxed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) {
        float dist_v = distances[v];
        if (dist_v < INF_DIST) {
            atomicAdd(d_relaxed, 1);  // Count vertices processed
            int start = row_offsets[v];
            int end = row_offsets[v + 1];
            for (int edge = start; edge < end; edge++) {
                int neighbor = col_indices[edge];
                float weight = edge_weights[edge];
                float new_dist = dist_v + weight;
                float old = atomicMinFloat(&distances[neighbor], new_dist);
                if (new_dist < old) {
                    atomicAdd(d_updated, 1);
                }
            }
        }
    }
}

int main() {
    Graph graph;
    graph.loadFromFile("datasets/dense_graph_20k.txt");

    int V = graph.num_vertices;
    int E = graph.num_edges;

    // Allocate device memory
    int *d_row_offsets, *d_col_indices, *d_updated, *d_relaxed;
    float *d_edge_weights, *d_distances;

    cudaMalloc(&d_row_offsets, sizeof(int) * (V + 1));
    cudaMalloc(&d_col_indices, sizeof(int) * E);
    cudaMalloc(&d_edge_weights, sizeof(float) * E);
    cudaMalloc(&d_distances, sizeof(float) * V);
    cudaMalloc(&d_updated, sizeof(int));
    cudaMalloc(&d_relaxed, sizeof(int));

    // Initialize
    std::vector<float> h_distances(V, INF_DIST);
    h_distances[0] = 0.0f;

    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), sizeof(int) * (V + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), sizeof(int) * E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_edge_weights, graph.edge_weights.data(), sizeof(float) * E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_distances, h_distances.data(), sizeof(float) * V, cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (V + blockSize - 1) / blockSize;

    // Run 3 iterations
    for (int iter = 0; iter < 3; iter++) {
        int h_updated = 0, h_relaxed = 0;
        cudaMemset(d_updated, 0, sizeof(int));
        cudaMemset(d_relaxed, 0, sizeof(int));

        sssp_bellman_ford_kernel_debug<<<gridSize, blockSize>>>(
            d_row_offsets, d_col_indices, d_edge_weights, d_distances, V, d_updated, d_relaxed);

        cudaDeviceSynchronize();

        cudaMemcpy(&h_updated, d_updated, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_relaxed, d_relaxed, sizeof(int), cudaMemcpyDeviceToHost);

        std::cout << "Iteration " << iter << ": processed " << h_relaxed << " vertices, "
                  << h_updated << " updates\n";

        if (h_updated == 0) {
            std::cout << "  Converged!\n";
            break;
        }
    }

    // Check results
    cudaMemcpy(h_distances.data(), d_distances, sizeof(float) * V, cudaMemcpyDeviceToHost);

    std::cout << "\nSample distances:\n";
    std::cout << "d[0] = " << h_distances[0] << "\n";
    std::cout << "d[20] = " << h_distances[20] << "\n";
    std::cout << "d[277] = " << h_distances[277] << "\n";

    // Count reachable vertices
    int reachable = 0;
    for (int i = 0; i < V; i++) {
        if (h_distances[i] < INF_DIST) reachable++;
    }
    std::cout << "\nReachable vertices: " << reachable << " out of " << V << "\n";

    // Cleanup
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_edge_weights);
    cudaFree(d_distances);
    cudaFree(d_updated);
    cudaFree(d_relaxed);

    return 0;
}
