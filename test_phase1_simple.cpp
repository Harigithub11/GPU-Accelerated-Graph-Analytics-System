#include "src/core/graph.h"
#include "src/core/timer.h"
#include <iostream>
#include <vector>

// Forward declarations
void bfs_cpu_serial(const Graph&, int, std::vector<int>&);
void bfs_gpu_baseline(const Graph&, int, std::vector<int>&);

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_levels;
};

void bfs_gpu_phase1(const Graph&, int, std::vector<int>&, GPUTimingResult*);

void test_graph(const std::string& filename) {
    Graph graph;
    graph.loadFromFile(filename);

    if (graph.num_vertices == 0) {
        std::cout << "Could not load graph!\n";
        return;
    }

    std::cout << "\n" << std::string(60, '=') << "\n";
    std::cout << "Testing: " << filename << "\n";
    std::cout << std::string(60, '=') << "\n";
    std::cout << "Vertices: " << graph.num_vertices << "\n";
    std::cout << "Edges: " << graph.num_edges << "\n";

    double avg_degree = (2.0 * graph.num_edges) / graph.num_vertices;
    std::cout << "Avg Degree: " << avg_degree << "\n\n";

    std::vector<int> cpu_distances, gpu_baseline_distances, gpu_phase1_distances;
    Timer timer;
    const int num_runs = 5;

    // CPU Baseline
    std::cout << "Running CPU BFS...\n";
    double total_cpu = 0;
    for (int i = 0; i < num_runs; i++) {
        timer.start();
        bfs_cpu_serial(graph, 0, cpu_distances);
        timer.stop();
        total_cpu += timer.getMilliseconds();
    }
    double avg_cpu = total_cpu / num_runs;
    std::cout << "CPU Time: " << avg_cpu << " ms\n\n";

    // GPU Baseline - warmup
    std::cout << "Warming up GPU baseline...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<int> warmup;
        bfs_gpu_baseline(graph, 0, warmup);
    }

    std::cout << "Running GPU Baseline BFS...\n";
    double total_baseline = 0;
    for (int i = 0; i < num_runs; i++) {
        timer.start();
        bfs_gpu_baseline(graph, 0, gpu_baseline_distances);
        timer.stop();
        total_baseline += timer.getMilliseconds();
    }
    double avg_baseline = total_baseline / num_runs;
    std::cout << "GPU Baseline Time: " << avg_baseline << " ms\n";
    std::cout << "Baseline Speedup vs CPU: " << (avg_cpu / avg_baseline) << "x\n\n";

    // GPU Phase 1 - warmup
    std::cout << "Warming up GPU Phase 1...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<int> warmup;
        bfs_gpu_phase1(graph, 0, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 1 BFS...\n";
    double total_phase1 = 0;
    GPUTimingResult timing;
    for (int i = 0; i < num_runs; i++) {
        bfs_gpu_phase1(graph, 0, gpu_phase1_distances, &timing);
        total_phase1 += timing.total_time_ms;
    }
    double avg_phase1 = total_phase1 / num_runs;
    std::cout << "GPU Phase 1 Time: " << avg_phase1 << " ms\n";
    std::cout << "  - Kernel Time: " << timing.kernel_time_ms << " ms\n";
    std::cout << "  - MemCpy Time: " << timing.memcpy_time_ms << " ms\n";
    std::cout << "  - BFS Levels: " << timing.num_levels << "\n";
    std::cout << "Phase 1 Speedup vs CPU: " << (avg_cpu / avg_phase1) << "x\n";
    std::cout << "Phase 1 Speedup vs Baseline: " << (avg_baseline / avg_phase1) << "x\n";
    std::cout << "Phase 1 Improvement: " << ((avg_baseline - avg_phase1) / avg_baseline * 100) << "%\n\n";

    // Correctness check
    bool baseline_correct = (cpu_distances == gpu_baseline_distances);
    bool phase1_correct = (cpu_distances == gpu_phase1_distances);

    std::cout << "Correctness:\n";
    std::cout << "  Baseline: " << (baseline_correct ? "PASS" : "FAIL") << "\n";
    std::cout << "  Phase 1:  " << (phase1_correct ? "PASS" : "FAIL") << "\n\n";

    if (phase1_correct && avg_phase1 < avg_baseline) {
        std::cout << "SUCCESS! Phase 1 is faster and correct!\n";
    } else if (!phase1_correct) {
        std::cout << "ERROR: Phase 1 produced incorrect results!\n";
    } else {
        std::cout << "Phase 1 is slower (GPU overhead dominates on small graphs)\n";
    }
}

int main() {
    std::cout << "=== Phase 1 BFS Test - Multiple Graph Sizes ===\n";

    std::vector<std::string> test_files = {
        "datasets/dense_graph_20k.txt",
        "datasets/large_graph_50k.txt",
        "datasets/large_graph_100k.txt",
        "datasets/large_graph_200k.txt"
    };

    for (const auto& filename : test_files) {
        test_graph(filename);
    }

    std::cout << "\n" << std::string(60, '=') << "\n";
    std::cout << "All tests complete!\n";
    std::cout << std::string(60, '=') << "\n";

    return 0;
}
