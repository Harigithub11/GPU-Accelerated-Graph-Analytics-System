#include "src/core/graph.h"
#include "src/core/timer.h"
#include <iostream>
#include <vector>
#include <cmath>

void sssp_cpu_dijkstra(const Graph&, int, std::vector<float>&);

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_iterations;
};

void sssp_gpu_phase2(const Graph&, int, std::vector<float>&, GPUTimingResult*);
void sssp_gpu_phase3(const Graph&, int, std::vector<float>&, GPUTimingResult*);

bool compare_distances(const std::vector<float>& a, const std::vector<float>& b, float epsilon = 0.01f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        // Both infinite or both finite
        bool a_inf = std::isinf(a[i]) || a[i] > 1e20f;
        bool b_inf = std::isinf(b[i]) || b[i] > 1e20f;

        if (a_inf && b_inf) continue;  // Both unreachable
        if (a_inf != b_inf) return false;  // One reachable, one not

        // Both finite - check difference
        if (std::abs(a[i] - b[i]) > epsilon) {
            return false;
        }
    }
    return true;
}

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

    std::vector<float> cpu_distances, gpu_phase2_distances, gpu_phase3_distances;
    Timer timer;
    const int num_runs = 5;

    // CPU
    std::cout << "Running CPU SSSP (Dijkstra)...\n";
    double total_cpu = 0;
    for (int i = 0; i < num_runs; i++) {
        timer.start();
        sssp_cpu_dijkstra(graph, 0, cpu_distances);
        timer.stop();
        total_cpu += timer.getMilliseconds();
    }
    double avg_cpu = total_cpu / num_runs;
    std::cout << "CPU Time: " << avg_cpu << " ms\n\n";

    // Phase 2 warmup
    std::cout << "Warming up GPU Phase 2...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<float> warmup;
        sssp_gpu_phase2(graph, 0, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 2 (Work Queue)...\n";
    double total_phase2 = 0;
    GPUTimingResult timing2;
    for (int i = 0; i < num_runs; i++) {
        sssp_gpu_phase2(graph, 0, gpu_phase2_distances, &timing2);
        total_phase2 += timing2.total_time_ms;
    }
    double avg_phase2 = total_phase2 / num_runs;
    std::cout << "Phase 2 Time: " << avg_phase2 << " ms\n\n";

    // Phase 3 warmup
    std::cout << "Warming up GPU Phase 3...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<float> warmup;
        sssp_gpu_phase3(graph, 0, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 3 (Delta-Stepping)...\n";
    double total_phase3 = 0;
    GPUTimingResult timing3;
    for (int i = 0; i < num_runs; i++) {
        sssp_gpu_phase3(graph, 0, gpu_phase3_distances, &timing3);
        total_phase3 += timing3.total_time_ms;
    }
    double avg_phase3 = total_phase3 / num_runs;

    std::cout << "\n=== Results ===\n";
    std::cout << "CPU Time:      " << avg_cpu << " ms\n";
    std::cout << "Phase 2 Time:  " << avg_phase2 << " ms (Speedup: " << (avg_cpu / avg_phase2) << "x)\n";
    std::cout << "Phase 3 Time:  " << avg_phase3 << " ms (Speedup: " << (avg_cpu / avg_phase3) << "x)\n";
    std::cout << "\nPhase 3 Details:\n";
    std::cout << "  - Kernel: " << timing3.kernel_time_ms << " ms\n";
    std::cout << "  - MemCpy: " << timing3.memcpy_time_ms << " ms\n";
    std::cout << "  - Bucket Iterations: " << timing3.num_iterations << "\n";
    std::cout << "\nPhase 3 vs Phase 2: " << (avg_phase2 / avg_phase3) << "x\n";
    std::cout << "Phase 3 Improvement: " << ((avg_phase2 - avg_phase3) / avg_phase2 * 100) << "%\n";

    // Correctness
    bool phase2_correct = compare_distances(cpu_distances, gpu_phase2_distances);
    bool phase3_correct = compare_distances(cpu_distances, gpu_phase3_distances);

    std::cout << "\nCorrectness:\n";
    std::cout << "  Phase 2: " << (phase2_correct ? "PASS" : "FAIL") << "\n";
    std::cout << "  Phase 3: " << (phase3_correct ? "PASS" : "FAIL") << "\n";

    if (phase3_correct && avg_phase3 < avg_phase2) {
        std::cout << "\nSUCCESS! Phase 3 is faster and correct!\n";
    } else if (!phase3_correct) {
        std::cout << "\nERROR: Phase 3 produced incorrect results!\n";
    } else if (avg_phase3 >= avg_phase2) {
        std::cout << "\nPhase 3 is slower (delta-stepping overhead for this graph type)\n";
    }
}

int main() {
    std::cout << "=== Phase 3 SSSP Test - Delta-Stepping ===\n";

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
    std::cout << "Phase 3 SSSP tests complete!\n";
    std::cout << std::string(60, '=') << "\n";

    return 0;
}
