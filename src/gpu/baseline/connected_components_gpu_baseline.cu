#include <iostream>
#include "../../core/graph.h"
#include <cuda_runtime.h>
#include <vector>
#include <iostream>

__global__ void cc_kernel(const int* row_offsets, const int* col_indices, int* comp_ids, int V, bool* changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) {
        int my_comp = comp_ids[v];
        int start = row_offsets[v];
        int end = row_offsets[v + 1];
        int min_comp = my_comp;
        for (int edge = start; edge < end; edge++) {
            int neighbor = col_indices[edge];
            int neighbor_comp = comp_ids[neighbor];
            if (neighbor_comp < min_comp) min_comp = neighbor_comp;
        }
        if (min_comp < my_comp) {
            comp_ids[v] = min_comp;
            *changed = true;
        }
    }
}

void connected_components_gpu_baseline(const Graph& graph, std::vector<int>& component_ids) {
    int V = graph.num_vertices;
    int E = graph.num_edges;

    int *d_row_offsets, *d_col_indices, *d_comp_ids;
    bool *d_changed, h_changed;

    cudaMalloc(&d_row_offsets, sizeof(int) * (V + 1));
    cudaMalloc(&d_col_indices, sizeof(int) * E);
    cudaMalloc(&d_comp_ids, sizeof(int) * V);
    cudaMalloc(&d_changed, sizeof(bool));

    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), sizeof(int) * (V + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), sizeof(int) * E, cudaMemcpyHostToDevice);

    std::vector<int> h_comp_ids(V);
    for (int i = 0; i < V; i++) h_comp_ids[i] = i;
    cudaMemcpy(d_comp_ids, h_comp_ids.data(), sizeof(int) * V, cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (V + blockSize - 1) / blockSize;
    int iterations = 0;

    do {
        h_changed = false;
        cudaMemcpy(d_changed, &h_changed, sizeof(bool), cudaMemcpyHostToDevice);

        cc_kernel<<<gridSize, blockSize>>>(d_row_offsets, d_col_indices, d_comp_ids, V, d_changed);
        cudaDeviceSynchronize();

        cudaMemcpy(&h_changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost);
        iterations++;
    } while (h_changed);

    component_ids.resize(V);
    cudaMemcpy(component_ids.data(), d_comp_ids, sizeof(int) * V, cudaMemcpyDeviceToHost);

    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_comp_ids);
    cudaFree(d_changed);

    std::cout << "GPU Connected Components converged in " << iterations << " iterations" << std::endl;
}
