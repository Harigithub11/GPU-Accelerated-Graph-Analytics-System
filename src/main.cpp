#include "core/graph.h"
#include "core/timer.h"
#include <iostream>
#include <vector>
#include <string>

// Forward declarations
void bfs_cpu_serial(const Graph&, int, std::vector<int>&);
void bfs_gpu_openacc(const Graph&, int, std::vector<int>&);

int main() {
    // Test with much larger graphs that should benefit GPU
    std::vector<std::string> test_files = {
        "datasets/dense_graph_20k.txt",
        "datasets/large_graph_50k.txt",
        "datasets/large_graph_100k.txt",
        "datasets/large_graph_200k.txt"
    };
    
    for (const auto& filename : test_files) {
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "Testing: " << filename << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        
        Graph graph;
        graph.loadFromFile(filename);
        
        if (graph.num_vertices == 0) {
            std::cout << "Could not load " << filename << ", skipping...\n";
            continue;
        }
        
        graph.printStats();
        
        double max_edges = (double)graph.num_vertices * (graph.num_vertices - 1) / 2;
        double density = (double)graph.num_edges / max_edges * 100;
        double avg_degree = (2.0 * graph.num_edges) / graph.num_vertices;
        
        std::cout << "Graph Density: " << density << "%\n";
        std::cout << "Average Degree: " << avg_degree << "\n";
        
        // Skip tiny graphs
        if (graph.num_vertices < 10000) {
            std::cout << "Graph too small for meaningful GPU comparison\n";
            continue;
        }
        
        std::vector<int> cpu_distances, gpu_distances;
        Timer timer;

        // Multiple warmup runs for GPU
        std::cout << "Warming up GPU...\n";
        for (int i = 0; i < 3; i++) {
            std::vector<int> warmup_distances;
            bfs_gpu_openacc(graph, 0, warmup_distances);
        }

        // Multiple runs for statistical significance
        const int num_runs = 5;
        double total_cpu_time = 0, total_gpu_time = 0;
        
        std::cout << "Running benchmark (" << num_runs << " iterations)...\n";
        
        for (int i = 0; i < num_runs; i++) {
            // CPU run
            timer.start();
            bfs_cpu_serial(graph, 0, cpu_distances);
            timer.stop();
            double cpu_time = timer.getMilliseconds();
            total_cpu_time += cpu_time;
            
            // GPU run
            timer.start();
            bfs_gpu_openacc(graph, 0, gpu_distances);
            timer.stop();
            double gpu_time = timer.getMilliseconds();
            total_gpu_time += gpu_time;
            
            std::cout << "Run " << (i+1) << " - CPU: " << cpu_time << "ms, GPU: " << gpu_time << "ms";
            if (cpu_time > gpu_time) {
                std::cout << "GPU faster by " << (cpu_time/gpu_time) << "x";
            } else {
                std::cout << "CPU faster by " << (gpu_time/cpu_time) << "x";
            }
            std::cout << std::endl;
        }
        
        double avg_cpu = total_cpu_time / num_runs;
        double avg_gpu = total_gpu_time / num_runs;
        
        // Performance analysis
        std::cout << "\n=== Performance Analysis ===\n";
        std::cout << "Average CPU Time: " << avg_cpu << " ms\n";
        std::cout << "Average GPU Time: " << avg_gpu << " ms\n";
        std::cout << "Speedup: " << (avg_cpu / avg_gpu) << "x\n";
        
        if (avg_cpu / avg_gpu > 1.0) {
            std::cout << "GPU is " << (avg_cpu / avg_gpu) << "x faster!\n";
            std::cout << "GPU Performance Gain: " << ((avg_cpu - avg_gpu) / avg_cpu * 100) << "%\n";
        } else {
            std::cout << "CPU is still " << (avg_gpu / avg_cpu) << "x faster (GPU overhead dominates)\n";
            std::cout << "CPU Performance Advantage: " << ((avg_gpu - avg_cpu) / avg_gpu * 100) << "%\n";
        }

        // Correctness check
        bool correct = (cpu_distances == gpu_distances);
        std::cout << "Correctness: " << (correct ? "✓ PASS" : "✗ FAIL") << std::endl;
        
        // Memory usage analysis
        size_t graph_memory = (graph.row_offsets.size() + graph.col_indices.size()) * sizeof(int) + 
                             graph.edge_weights.size() * sizeof(float);
        std::cout << "Graph memory usage: " << (graph_memory / 1024.0 / 1024.0) << " MB\n";
        
        // Throughput analysis
        double edges_per_ms_cpu = graph.num_edges / avg_cpu;
        double edges_per_ms_gpu = graph.num_edges / avg_gpu;
        std::cout << "CPU Throughput: " << edges_per_ms_cpu << " edges/ms\n";
        std::cout << "GPU Throughput: " << edges_per_ms_gpu << " edges/ms\n";
        
        // When GPU becomes beneficial
        if (avg_cpu / avg_gpu > 1.0) {
            std::cout << "GPU acceleration achieved! Recommended for graphs of this size and density.\n";
        } else {
            std::cout << "Consider larger graphs (>100k vertices) or higher density for GPU benefits.\n";
        }
    }
    
    std::cout << "\n" << std::string(60, '=') << std::endl;
    std::cout << "Benchmark Complete!" << std::endl;
    std::cout << std::string(60, '=') << std::endl;
    
    return 0;
}