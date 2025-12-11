#include "src/core/graph.h"
#include "src/core/timer.h"
#include <iostream>
#include <vector>

void bfs_cpu_serial(const Graph&, int, std::vector<int>&);

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_levels;
    int num_push_iterations;
    int num_pull_iterations;
};

void bfs_gpu_phase3(const Graph&, int, std::vector<int>&, GPUTimingResult*);
void bfs_gpu_phase3b(const Graph&, int, std::vector<int>&, GPUTimingResult*);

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
    std::cout << "Avg Degree: " << avg_degree << "\n";

    // Build transpose graph for direction-optimizing BFS
    std::cout << "Building transpose graph for pull phase...\n";
    graph.buildTranspose();
    std::cout << "Transpose built.\n\n";

    std::vector<int> cpu_distances, gpu_phase3_distances, gpu_phase3b_distances;
    Timer timer;
    const int num_runs = 5;

    // CPU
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

    // Phase 3 warmup
    std::cout << "Warming up GPU Phase 3...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<int> warmup;
        bfs_gpu_phase3(graph, 0, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 3 (Direction-Optimized)...\n";
    double total_phase3 = 0;
    GPUTimingResult timing3;
    for (int i = 0; i < num_runs; i++) {
        bfs_gpu_phase3(graph, 0, gpu_phase3_distances, &timing3);
        total_phase3 += timing3.total_time_ms;
    }
    double avg_phase3 = total_phase3 / num_runs;
    std::cout << "Phase 3 Time: " << avg_phase3 << " ms\n\n";

    // Phase 3b warmup
    std::cout << "Warming up GPU Phase 3b...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<int> warmup;
        bfs_gpu_phase3b(graph, 0, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 3b (Warp+SharedMem Optimized)...\n";
    double total_phase3b = 0;
    GPUTimingResult timing3b;
    for (int i = 0; i < num_runs; i++) {
        bfs_gpu_phase3b(graph, 0, gpu_phase3b_distances, &timing3b);
        total_phase3b += timing3b.total_time_ms;
    }
    double avg_phase3b = total_phase3b / num_runs;

    std::cout << "\n=== Results ===\n";
    std::cout << "CPU Time:      " << avg_cpu << " ms\n";
    std::cout << "Phase 3 Time:  " << avg_phase3 << " ms (Speedup: " << (avg_cpu / avg_phase3) << "x)\n";
    std::cout << "Phase 3b Time: " << avg_phase3b << " ms (Speedup: " << (avg_cpu / avg_phase3b) << "x)\n";
    std::cout << "\nPhase 3b Details:\n";
    std::cout << "  - Kernel: " << timing3b.kernel_time_ms << " ms\n";
    std::cout << "  - MemCpy: " << timing3b.memcpy_time_ms << " ms\n";
    std::cout << "  - Levels: " << timing3b.num_levels << "\n";
    std::cout << "  - Push iterations: " << timing3b.num_push_iterations << "\n";
    std::cout << "  - Pull iterations: " << timing3b.num_pull_iterations << "\n";
    std::cout << "\nPhase 3b vs Phase 3: " << (avg_phase3 / avg_phase3b) << "x\n";
    std::cout << "Phase 3b Improvement: " << ((avg_phase3 - avg_phase3b) / avg_phase3 * 100) << "%\n";

    // Correctness
    bool phase3_correct = (cpu_distances == gpu_phase3_distances);
    bool phase3b_correct = (cpu_distances == gpu_phase3b_distances);

    std::cout << "\nCorrectness:\n";
    std::cout << "  Phase 3:  " << (phase3_correct ? "PASS" : "FAIL") << "\n";
    std::cout << "  Phase 3b: " << (phase3b_correct ? "PASS" : "FAIL") << "\n";

    if (phase3b_correct && avg_phase3b < avg_phase3) {
        std::cout << "\nSUCCESS! Phase 3b is faster and correct!\n";
    } else if (!phase3b_correct) {
        std::cout << "\nERROR: Phase 3b produced incorrect results!\n";
    } else if (avg_phase3b >= avg_phase3) {
        std::cout << "\nPhase 3b is slower (warp/shared memory overhead not beneficial)\n";
    }
}

int main() {
    std::cout << "=== Phase 3b BFS Test - Warp+SharedMem Optimization ===\n";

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
    std::cout << "Phase 3b BFS tests complete!\n";
    std::cout << std::string(60, '=') << "\n";

    return 0;
}
