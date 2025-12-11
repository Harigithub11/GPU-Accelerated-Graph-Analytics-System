#include "../core/graph.h"
#include <vector>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

__global__ void bfs_kernel(const int* row_offsets, const int* col_indices, 
                          int* distances, int* frontier, int* next_frontier,
                          int num_vertices, int current_level, int* has_work) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_vertices && frontier[tid]) {
        *has_work = 1;
        
        int start = row_offsets[tid];
        int end = row_offsets[tid + 1];
        
        for (int i = start; i < end; i++) {
            int neighbor = col_indices[i];
            if (atomicCAS(&distances[neighbor], -1, current_level + 1) == -1) {
                next_frontier[neighbor] = 1;
            }
        }
    }
}

__global__ void swap_frontiers(int* frontier, int* next_frontier, int num_vertices) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_vertices) {
        frontier[tid] = next_frontier[tid];
        next_frontier[tid] = 0;
    }
}

void bfs_gpu_openacc(const Graph& graph, int start_vertex, std::vector<int>& distances) {
    int n = graph.num_vertices;
    distances.assign(n, -1);
    distances[start_vertex] = 0;
    
    // Device memory allocation
    int *d_distances, *d_frontier, *d_next_frontier, *d_row_offsets, *d_col_indices, *d_has_work;
    
    cudaMalloc(&d_distances, n * sizeof(int));
    cudaMalloc(&d_frontier, n * sizeof(int));
    cudaMalloc(&d_next_frontier, n * sizeof(int));
    cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int));
    cudaMalloc(&d_col_indices, graph.num_edges * sizeof(int));
    cudaMalloc(&d_has_work, sizeof(int));
    
    // Initialize frontier
    std::vector<int> frontier(n, 0);
    std::vector<int> next_frontier(n, 0);
    frontier[start_vertex] = 1;
    
    // Copy data to device
    cudaMemcpy(d_distances, distances.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_frontier, frontier.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_next_frontier, next_frontier.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_offsets, graph.row_offsets.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, graph.col_indices.data(), graph.num_edges * sizeof(int), cudaMemcpyHostToDevice);
    
    int level = 0;
    int has_work = 1;
    
    // Calculate grid and block dimensions
    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    
    while (has_work) {
        has_work = 0;
        cudaMemcpy(d_has_work, &has_work, sizeof(int), cudaMemcpyHostToDevice);
        
        // Launch BFS kernel
        bfs_kernel<<<grid_size, block_size>>>(d_row_offsets, d_col_indices, 
                                             d_distances, d_frontier, d_next_frontier,
                                             n, level, d_has_work);
        
        cudaDeviceSynchronize();
        
        // Check if there's more work
        cudaMemcpy(&has_work, d_has_work, sizeof(int), cudaMemcpyDeviceToHost);
        
        if (has_work) {
            // Swap frontiers
            swap_frontiers<<<grid_size, block_size>>>(d_frontier, d_next_frontier, n);
            cudaDeviceSynchronize();
        }
        
        level++;
    }
    
    // Copy result back to host
    cudaMemcpy(distances.data(), d_distances, n * sizeof(int), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_distances);
    cudaFree(d_frontier);
    cudaFree(d_next_frontier);
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_has_work);
}