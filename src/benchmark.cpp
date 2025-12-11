#include "core/graph.h"
#include "core/timer.h"
#include <iostream>
#include <vector>
#include <string>

// Forward declarations
void bfs_cpu_serial(const Graph&, int, std::vector<int>&);
void bfs_gpu_openacc(const Graph&, int, std::vector<int>&);

void run_benchmark(const std::string& filename) {
    Graph graph;
    graph.loadFromFile(filename);
    graph.printStats();

    std::vector<int> cpu_distances, gpu_distances;
    Timer timer;

    std::cout << "\nRunning CPU BFS...\n";
    timer.start();
    bfs_cpu_serial(graph, 0, cpu_distances);
    timer.stop();
    timer.printElapsed("CPU BFS Time");

    std::cout << "\nRunning GPU BFS...\n";
    timer.start();
    bfs_gpu_openacc(graph, 0, gpu_distances);
    timer.stop();
    timer.printElapsed("GPU BFS Time");

    bool correct = (cpu_distances == gpu_distances);
    std::cout << "\nCorrectness: " << (correct ? "PASS" : "FAIL") << std::endl;
}