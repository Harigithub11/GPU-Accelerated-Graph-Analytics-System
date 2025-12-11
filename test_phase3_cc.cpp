#include "src/core/graph.h"
#include "src/core/timer.h"
#include <iostream>
#include <vector>
#include <map>

void connected_components_cpu(const Graph&, std::vector<int>&);

struct GPUTimingResult {
    double total_time_ms;
    double kernel_time_ms;
    double memcpy_time_ms;
    int num_iterations;
};

void connected_components_gpu_phase1(const Graph&, std::vector<int>&, GPUTimingResult*);
void connected_components_gpu_phase3(const Graph&, std::vector<int>&, GPUTimingResult*);

// Helper: Normalize component IDs for comparison
void normalize_components(std::vector<int>& comp_ids) {
    std::map<int, int> mapping;
    int next_id = 0;

    for (size_t i = 0; i < comp_ids.size(); i++) {
        if (mapping.find(comp_ids[i]) == mapping.end()) {
            mapping[comp_ids[i]] = next_id++;
        }
        comp_ids[i] = mapping[comp_ids[i]];
    }
}

// Helper: Check if two component assignments are equivalent
bool components_equivalent(std::vector<int> a, std::vector<int> b) {
    if (a.size() != b.size()) return false;

    normalize_components(a);
    normalize_components(b);

    return a == b;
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

    std::vector<int> cpu_components, gpu_phase1_components, gpu_phase3_components;
    Timer timer;
    const int num_runs = 5;

    // CPU
    std::cout << "Running CPU Connected Components...\n";
    double total_cpu = 0;
    for (int i = 0; i < num_runs; i++) {
        timer.start();
        connected_components_cpu(graph, cpu_components);
        timer.stop();
        total_cpu += timer.getMilliseconds();
    }
    double avg_cpu = total_cpu / num_runs;
    std::cout << "CPU Time: " << avg_cpu << " ms\n\n";

    // Phase 1 warmup
    std::cout << "Warming up GPU Phase 1...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<int> warmup;
        connected_components_gpu_phase1(graph, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 1...\n";
    double total_phase1 = 0;
    GPUTimingResult timing1;
    for (int i = 0; i < num_runs; i++) {
        connected_components_gpu_phase1(graph, gpu_phase1_components, &timing1);
        total_phase1 += timing1.total_time_ms;
    }
    double avg_phase1 = total_phase1 / num_runs;
    std::cout << "Phase 1 Time: " << avg_phase1 << " ms\n\n";

    // Phase 3 warmup
    std::cout << "Warming up GPU Phase 3...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<int> warmup;
        connected_components_gpu_phase3(graph, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 3 (Warp-Optimized)...\n";
    double total_phase3 = 0;
    GPUTimingResult timing3;
    for (int i = 0; i < num_runs; i++) {
        connected_components_gpu_phase3(graph, gpu_phase3_components, &timing3);
        total_phase3 += timing3.total_time_ms;
    }
    double avg_phase3 = total_phase3 / num_runs;

    std::cout << "\n=== Results ===\n";
    std::cout << "CPU Time:      " << avg_cpu << " ms\n";
    std::cout << "Phase 1 Time:  " << avg_phase1 << " ms (Speedup: " << (avg_cpu / avg_phase1) << "x)\n";
    std::cout << "Phase 3 Time:  " << avg_phase3 << " ms (Speedup: " << (avg_cpu / avg_phase3) << "x)\n";
    std::cout << "\nPhase 3 Details:\n";
    std::cout << "  - Kernel: " << timing3.kernel_time_ms << " ms\n";
    std::cout << "  - MemCpy: " << timing3.memcpy_time_ms << " ms\n";
    std::cout << "  - Iterations: " << timing3.num_iterations << "\n";
    std::cout << "\nPhase 3 vs Phase 1: " << (avg_phase1 / avg_phase3) << "x\n";
    std::cout << "Phase 3 Improvement: " << ((avg_phase1 - avg_phase3) / avg_phase1 * 100) << "%\n";

    // Correctness
    bool phase1_correct = components_equivalent(cpu_components, gpu_phase1_components);
    bool phase3_correct = components_equivalent(cpu_components, gpu_phase3_components);

    std::cout << "\nCorrectness:\n";
    std::cout << "  Phase 1: " << (phase1_correct ? "PASS" : "FAIL") << "\n";
    std::cout << "  Phase 3: " << (phase3_correct ? "PASS" : "FAIL") << "\n";

    if (phase3_correct && avg_phase3 < avg_phase1) {
        std::cout << "\nSUCCESS! Phase 3 is faster and correct!\n";
    } else if (!phase3_correct) {
        std::cout << "\nERROR: Phase 3 produced incorrect results!\n";
    } else if (avg_phase3 >= avg_phase1) {
        std::cout << "\nPhase 3 is slower (warp overhead not beneficial for this graph)\n";
    }
}

int main() {
    std::cout << "=== Phase 3 Connected Components Test - Warp Optimization ===\n";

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
    std::cout << "Phase 3 Connected Components tests complete!\n";
    std::cout << std::string(60, '=') << "\n";

    return 0;
}
