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
};

void bfs_gpu_phase3b(const Graph&, int, std::vector<int>&, GPUTimingResult*);
void bfs_gpu_phase3_streams(const Graph&, int, std::vector<int>&, GPUTimingResult*);

bool compare_distances(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] != b[i]) return false;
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

    std::vector<int> cpu_distances, gpu_phase3b_distances, gpu_streams_distances;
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

    // Phase 3b warmup
    std::cout << "Warming up GPU Phase 3b...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<int> warmup;
        bfs_gpu_phase3b(graph, 0, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 3b (Memory Coalescing)...\n";
    double total_phase3b = 0;
    GPUTimingResult timing3b;
    for (int i = 0; i < num_runs; i++) {
        bfs_gpu_phase3b(graph, 0, gpu_phase3b_distances, &timing3b);
        total_phase3b += timing3b.total_time_ms;
    }
    double avg_phase3b = total_phase3b / num_runs;
    std::cout << "Phase 3b Time: " << avg_phase3b << " ms\n\n";

    // Phase 3 Streams warmup
    std::cout << "Warming up GPU Phase 3 Streams...\n";
    for (int i = 0; i < 3; i++) {
        std::vector<int> warmup;
        bfs_gpu_phase3_streams(graph, 0, warmup, nullptr);
    }

    std::cout << "Running GPU Phase 3 (CUDA Streams)...\n";
    double total_streams = 0;
    GPUTimingResult timing_streams;
    for (int i = 0; i < num_runs; i++) {
        bfs_gpu_phase3_streams(graph, 0, gpu_streams_distances, &timing_streams);
        total_streams += timing_streams.total_time_ms;
    }
    double avg_streams = total_streams / num_runs;

    std::cout << "\n=== Results ===\n";
    std::cout << "CPU Time:        " << avg_cpu << " ms\n";
    std::cout << "Phase 3b Time:   " << avg_phase3b << " ms (Speedup: " << (avg_cpu / avg_phase3b) << "x)\n";
    std::cout << "Streams Time:    " << avg_streams << " ms (Speedup: " << (avg_cpu / avg_streams) << "x)\n";
    std::cout << "\nStreams Details:\n";
    std::cout << "  - Kernel: " << timing_streams.kernel_time_ms << " ms\n";
    std::cout << "  - MemCpy: " << timing_streams.memcpy_time_ms << " ms\n";
    std::cout << "  - Levels: " << timing_streams.num_levels << "\n";
    std::cout << "\nStreams vs Phase 3b: " << (avg_phase3b / avg_streams) << "x\n";
    std::cout << "Streams Improvement: " << ((avg_phase3b - avg_streams) / avg_phase3b * 100) << "%\n";

    // Correctness
    bool phase3b_correct = compare_distances(cpu_distances, gpu_phase3b_distances);
    bool streams_correct = compare_distances(cpu_distances, gpu_streams_distances);

    std::cout << "\nCorrectness:\n";
    std::cout << "  Phase 3b: " << (phase3b_correct ? "PASS" : "FAIL") << "\n";
    std::cout << "  Streams:  " << (streams_correct ? "PASS" : "FAIL") << "\n";

    if (streams_correct && avg_streams < avg_phase3b) {
        std::cout << "\nSUCCESS! CUDA Streams is faster and correct!\n";
    } else if (!streams_correct) {
        std::cout << "\nERROR: CUDA Streams produced incorrect results!\n";
    } else if (avg_streams >= avg_phase3b) {
        std::cout << "\nStreams is slower (overhead may outweigh benefits for this graph)\n";
    }
}

int main() {
    std::cout << "=== Phase 3 CUDA Streams Test ===\n";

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
    std::cout << "Phase 3 CUDA Streams tests complete!\n";
    std::cout << std::string(60, '=') << "\n";

    return 0;
}
