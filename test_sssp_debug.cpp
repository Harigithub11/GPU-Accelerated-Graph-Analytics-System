#include "src/core/graph.h"
#include <iostream>
#include <vector>
#include <limits>

void sssp_cpu_dijkstra(const Graph&, int, std::vector<float>&);

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_iterations;
};

void sssp_gpu_phase1(const Graph&, int, std::vector<float>&, GPUTimingResult*);

int main() {
    Graph graph;
    graph.loadFromFile("datasets/dense_graph_20k.txt");

    std::cout << "Graph loaded: " << graph.num_vertices << " vertices, " << graph.num_edges << " edges\n";

    // Check first few edges
    std::cout << "\nFirst 20 edges:\n";
    for (int v = 0; v < std::min(5, graph.num_vertices); v++) {
        int start = graph.row_offsets[v];
        int end = graph.row_offsets[v + 1];
        std::cout << "Vertex " << v << " has " << (end - start) << " outgoing edges:\n";
        for (int e = start; e < std::min(start + 4, end); e++) {
            std::cout << "  -> " << graph.col_indices[e] << " (weight " << graph.edge_weights[e] << ")\n";
        }
    }

    // Run CPU SSSP
    std::vector<float> cpu_distances;
    sssp_cpu_dijkstra(graph, 0, cpu_distances);

    std::cout << "\nCPU SSSP distances (vertices 0-19 and direct neighbors of 0):\n";
    for (int i = 0; i < std::min(20, (int)cpu_distances.size()); i++) {
        std::cout << "d[" << i << "] = " << cpu_distances[i] << "\n";
    }
    std::cout << "d[20] = " << cpu_distances[20] << "\n";
    std::cout << "d[277] = " << cpu_distances[277] << "\n";
    std::cout << "d[559] = " << cpu_distances[559] << "\n";
    std::cout << "d[1004] = " << cpu_distances[1004] << "\n";

    // Run GPU Phase 1
    std::vector<float> gpu_distances;
    GPUTimingResult timing;
    sssp_gpu_phase1(graph, 0, gpu_distances, &timing);

    std::cout << "\nGPU Phase 1 distances (vertices 0-19 and direct neighbors of 0):\n";
    for (int i = 0; i < std::min(20, (int)gpu_distances.size()); i++) {
        std::cout << "d[" << i << "] = " << gpu_distances[i] << "\n";
    }
    std::cout << "d[20] = " << gpu_distances[20] << "\n";
    std::cout << "d[277] = " << gpu_distances[277] << "\n";
    std::cout << "d[559] = " << gpu_distances[559] << "\n";
    std::cout << "d[1004] = " << gpu_distances[1004] << "\n";

    // Compare
    std::cout << "\nDifferences (first 20):\n";
    int diff_count = 0;
    for (int i = 0; i < std::min(20, (int)cpu_distances.size()); i++) {
        float diff = std::abs(cpu_distances[i] - gpu_distances[i]);
        if (diff > 0.01f) {
            std::cout << "d[" << i << "]: CPU=" << cpu_distances[i] << " GPU=" << gpu_distances[i] << " diff=" << diff << "\n";
            diff_count++;
        }
    }

    // Count total differences
    int total_diffs = 0;
    for (int i = 0; i < (int)cpu_distances.size(); i++) {
        if (std::abs(cpu_distances[i] - gpu_distances[i]) > 0.01f) {
            total_diffs++;
        }
    }

    std::cout << "\nTotal differences: " << total_diffs << " out of " << cpu_distances.size() << " vertices\n";

    return 0;
}
