# Usage Guide

This guide provides detailed instructions for building, running, and using the GPU-Accelerated Graph Analytics System.

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Building the Project](#building-the-project)
4. [Running Benchmarks](#running-benchmarks)
5. [Testing Individual Algorithms](#testing-individual-algorithms)
6. [API Reference](#api-reference)
7. [Creating Custom Graphs](#creating-custom-graphs)
8. [Troubleshooting](#troubleshooting)

## Prerequisites

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA Compute Capability 6.0+ (Pascal architecture or newer)
  - Recommended: RTX 3060 or higher
  - Minimum: GTX 1060
- **GPU Memory**: 2 GB minimum, 6 GB+ recommended
- **System RAM**: 8 GB minimum, 16 GB+ recommended

### Software Requirements
- **CUDA Toolkit**: Version 11.0 or higher
  - Download: https://developer.nvidia.com/cuda-downloads
- **C++ Compiler**:
  - Windows: MSVC (Visual Studio 2019 or later) or MinGW
  - Linux: g++ 7.5 or higher
- **CMake** (optional): Version 3.18 or higher for automated builds

### Verify CUDA Installation

```bash
# Check CUDA version
nvcc --version

# Check GPU information
nvidia-smi

# Expected output should show:
# - CUDA Version: 11.0+
# - GPU Name and Memory
# - Driver Version
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Harigithub11/GPU-Accelerated-Graph-Analytics-System.git
cd GPU-Accelerated-Graph-Analytics-System
```

### 2. Verify Directory Structure

```bash
ls -la
# Should show:
# - src/
# - datasets/
# - results/
# - BUILD_INSTRUCTIONS.md
# - README.md
```

## Building the Project

### Quick Build (Recommended)

#### Windows
```batch
# Run the provided build script
build_and_run_phase1.bat

# Or manually compile:
nvcc -std=c++17 -O3 ^
  src/benchmark_phase1.cpp ^
  src/core/graph.cpp ^
  src/cpu/bfs_cpu.cpp ^
  src/cpu/sssp_cpu.cpp ^
  src/cpu/connected_components_cpu.cpp ^
  src/gpu/baseline/bfs_gpu_baseline.cu ^
  src/gpu/baseline/sssp_gpu_baseline.cu ^
  src/gpu/baseline/connected_components_gpu_baseline.cu ^
  src/gpu/phase1/bfs_gpu_phase1.cu ^
  src/gpu/phase1/sssp_gpu_phase1.cu ^
  src/gpu/phase1/connected_components_gpu_phase1.cu ^
  src/gpu/phase2/bfs_gpu_phase2.cu ^
  src/gpu/phase2/sssp_gpu_phase2.cu ^
  src/gpu/phase3/bfs_gpu_phase3.cu ^
  src/gpu/phase3/bfs_gpu_phase3b.cu ^
  src/gpu/phase3/connected_components_gpu_phase3.cu ^
  src/gpu/phase3/sssp_gpu_phase3.cu ^
  -o graph_analytics.exe

# Run
graph_analytics.exe
```

#### Linux
```bash
# Compile all phases
nvcc -std=c++17 -O3 \
  src/benchmark_phase1.cpp \
  src/core/graph.cpp \
  src/cpu/bfs_cpu.cpp \
  src/cpu/sssp_cpu.cpp \
  src/cpu/connected_components_cpu.cpp \
  src/gpu/baseline/bfs_gpu_baseline.cu \
  src/gpu/baseline/sssp_gpu_baseline.cu \
  src/gpu/baseline/connected_components_gpu_baseline.cu \
  src/gpu/phase1/bfs_gpu_phase1.cu \
  src/gpu/phase1/sssp_gpu_phase1.cu \
  src/gpu/phase1/connected_components_gpu_phase1.cu \
  src/gpu/phase2/bfs_gpu_phase2.cu \
  src/gpu/phase2/sssp_gpu_phase2.cu \
  src/gpu/phase3/bfs_gpu_phase3.cu \
  src/gpu/phase3/bfs_gpu_phase3b.cu \
  src/gpu/phase3/connected_components_gpu_phase3.cu \
  src/gpu/phase3/sssp_gpu_phase3.cu \
  -o graph_analytics

# Make executable
chmod +x graph_analytics

# Run
./graph_analytics
```

### Build Options

#### Debug Build (with device debugging)
```bash
nvcc -std=c++17 -g -G \
  src/benchmark_phase1.cpp \
  src/core/graph.cpp \
  [... other files ...] \
  -o graph_analytics_debug
```

#### Optimized Build (maximum performance)
```bash
nvcc -std=c++17 -O3 -use_fast_math \
  --generate-line-info \
  -arch=sm_75 \  # Change based on your GPU architecture
  src/benchmark_phase1.cpp \
  [... other files ...] \
  -o graph_analytics_fast
```

#### Architecture-Specific Build

Find your GPU's compute capability:
```bash
nvidia-smi --query-gpu=compute_cap --format=csv
```

Then build with:
```bash
# For RTX 3060/3070/3080 (Ampere, sm_86)
nvcc -std=c++17 -O3 -arch=sm_86 [...]

# For RTX 2060/2070/2080 (Turing, sm_75)
nvcc -std=c++17 -O3 -arch=sm_75 [...]

# For GTX 1060/1070/1080 (Pascal, sm_61)
nvcc -std=c++17 -O3 -arch=sm_61 [...]
```

## Running Benchmarks

### Comprehensive Benchmarks (All Algorithms, All Phases)

```bash
# Run full benchmark suite
./graph_analytics

# Output:
# - Console: Progress and summary
# - results/benchmark_results.csv: Detailed performance data
```

**Expected Output:**
```
=== GPU Graph Analytics Benchmark ===

Loading graph: datasets/graph_20000.txt
Vertices: 20000, Edges: 99234

--- BFS Benchmarks ---
CPU BFS Time: 15.32 ms
GPU Baseline BFS Time: 3.45 ms
GPU Phase 1 BFS Time: 2.48 ms (Improvement: 28.1%)
GPU Phase 2 BFS Time: 2.09 ms (Improvement: 39.4%)
GPU Phase 3 BFS Time: 2.96 ms
GPU Phase 3b BFS Time: 2.62 ms (Best: 2.09 ms)

--- SSSP Benchmarks ---
[...]

--- Connected Components Benchmarks ---
[...]

Results exported to: results/benchmark_results.csv
```

### Benchmark Specific Graph Sizes

Create a custom benchmark script:

```cpp
// custom_benchmark.cpp
#include "src/core/graph.h"
#include "src/gpu/phase3/bfs_gpu_phase3b.cu"

int main() {
    Graph graph;
    graph.loadFromFile("datasets/graph_100000.txt");

    std::vector<int> distances(graph.numVertices);

    // Run BFS 10 times for average timing
    float total_time = 0.0f;
    for (int i = 0; i < 10; i++) {
        float time = bfs_gpu_phase3b(
            graph.numVertices,
            graph.numEdges,
            graph.rowOffsets.data(),
            graph.colIndices.data(),
            0,
            distances.data()
        );
        total_time += time;
    }

    std::cout << "Average BFS Time: " << (total_time / 10) << " ms\n";
    return 0;
}
```

Compile and run:
```bash
nvcc custom_benchmark.cpp src/core/graph.cpp src/gpu/phase3/bfs_gpu_phase3b.cu -o custom_bench
./custom_bench
```

## Testing Individual Algorithms

### Test BFS (Phase 3b - Best Performance)

```bash
# Compile
nvcc test_phase3b_bfs.cpp \
  src/core/graph.cpp \
  src/gpu/phase3/bfs_gpu_phase3b.cu \
  -o test_bfs

# Run
./test_bfs
```

**Expected Output:**
```
Testing BFS Phase 3b on graph_20000.txt
Graph loaded: 20000 vertices, 99234 edges
Running BFS from source 0...
GPU Time: 2.62 ms
Validation: PASSED (all distances match CPU baseline)
Sample distances:
  Vertex 0: 0
  Vertex 1: 1
  Vertex 100: 3
  Vertex 1000: 5
```

### Test SSSP (Work-Queue Phase 3)

```bash
# Compile
nvcc test_phase3_sssp.cpp \
  src/core/graph.cpp \
  src/gpu/phase3/sssp_gpu_phase3.cu \
  -o test_sssp

# Run
./test_sssp
```

### Test Connected Components (Warp-Level Phase 3)

```bash
# Compile
nvcc test_phase3_cc.cpp \
  src/core/graph.cpp \
  src/gpu/phase3/connected_components_gpu_phase3.cu \
  -o test_cc

# Run
./test_cc
```

**Expected Output:**
```
Testing Connected Components Phase 3 on graph_20000.txt
Graph loaded: 20000 vertices, 99234 edges
Running warp-level Connected Components...
GPU Time: 0.91 ms
Number of components: 1 (fully connected graph)
Validation: PASSED
```

## API Reference

### Graph Class

```cpp
#include "src/core/graph.h"

class Graph {
public:
    int numVertices;
    int numEdges;
    std::vector<int> rowOffsets;      // CSR row pointers (size: V+1)
    std::vector<int> colIndices;      // CSR column indices (size: E)
    std::vector<float> edgeWeights;   // Edge weights for SSSP (size: E)

    // Load graph from file
    bool loadFromFile(const std::string& filename);

    // Build transpose graph for pull-based BFS (Phase 3)
    void buildTranspose(
        std::vector<int>& transpose_rowOffsets,
        std::vector<int>& transpose_colIndices
    );
};
```

### BFS API

#### Phase 3b (Best Performance - Recommended)

```cpp
#include "src/gpu/phase3/bfs_gpu_phase3b.cu"

float bfs_gpu_phase3b(
    int numVertices,
    int numEdges,
    const int* rowOffsets,      // CSR row offsets
    const int* colIndices,      // CSR column indices
    int source,                 // Source vertex ID
    int* distances              // Output: distances array (size: V)
);
// Returns: GPU execution time in milliseconds
```

**Example:**
```cpp
Graph g;
g.loadFromFile("datasets/graph_50000.txt");

std::vector<int> distances(g.numVertices);

float time = bfs_gpu_phase3b(
    g.numVertices,
    g.numEdges,
    g.rowOffsets.data(),
    g.colIndices.data(),
    0,  // Source vertex
    distances.data()
);

std::cout << "BFS Time: " << time << " ms\n";
std::cout << "Distance to vertex 1000: " << distances[1000] << "\n";
```

### SSSP API

#### Phase 3 (Work-Queue - Recommended)

```cpp
#include "src/gpu/phase3/sssp_gpu_phase3.cu"

float sssp_gpu_phase3(
    int numVertices,
    int numEdges,
    const int* rowOffsets,
    const int* colIndices,
    const float* edgeWeights,   // Edge weights
    int source,
    float* distances            // Output: distances array (size: V)
);
// Returns: GPU execution time in milliseconds
```

**Example:**
```cpp
Graph g;
g.loadFromFile("datasets/graph_50000.txt");

std::vector<float> distances(g.numVertices);

float time = sssp_gpu_phase3(
    g.numVertices,
    g.numEdges,
    g.rowOffsets.data(),
    g.colIndices.data(),
    g.edgeWeights.data(),
    0,  // Source vertex
    distances.data()
);

std::cout << "SSSP Time: " << time << " ms\n";
std::cout << "Shortest path to vertex 1000: " << distances[1000] << "\n";
```

### Connected Components API

#### Phase 3 (Warp-Level - Recommended)

```cpp
#include "src/gpu/phase3/connected_components_gpu_phase3.cu"

float connected_components_gpu_phase3(
    int numVertices,
    int numEdges,
    const int* rowOffsets,
    const int* colIndices,
    int* component_ids           // Output: component ID for each vertex
);
// Returns: GPU execution time in milliseconds
```

**Example:**
```cpp
Graph g;
g.loadFromFile("datasets/graph_50000.txt");

std::vector<int> components(g.numVertices);

float time = connected_components_gpu_phase3(
    g.numVertices,
    g.numEdges,
    g.rowOffsets.data(),
    g.colIndices.data(),
    components.data()
);

// Count unique components
std::set<int> unique_components(components.begin(), components.end());
std::cout << "CC Time: " << time << " ms\n";
std::cout << "Number of components: " << unique_components.size() << "\n";
```

## Creating Custom Graphs

### Graph File Format

The system uses a simple edge list format:

```
# graph_custom.txt
# Lines starting with # are comments
# Format: source_vertex destination_vertex [weight]

0 1 1.5
0 2 2.0
1 2 0.5
1 3 3.0
2 3 1.0
3 4 2.5
4 0 1.0
```

**Rules:**
- Vertex IDs must be integers starting from 0
- Edges are undirected (automatically added in reverse)
- Weights are optional (default: 1.0 for unweighted graphs)
- Comments start with `#`

### Generate Random Graph

```python
# generate_graph.py
import random

def generate_random_graph(num_vertices, avg_degree, filename):
    edges = set()
    num_edges = num_vertices * avg_degree // 2

    with open(filename, 'w') as f:
        f.write(f"# Random graph: {num_vertices} vertices, ~{num_edges} edges\n")

        while len(edges) < num_edges:
            u = random.randint(0, num_vertices - 1)
            v = random.randint(0, num_vertices - 1)
            if u != v:  # No self-loops
                edge = tuple(sorted([u, v]))
                if edge not in edges:
                    edges.add(edge)
                    weight = round(random.uniform(1.0, 10.0), 2)
                    f.write(f"{edge[0]} {edge[1]} {weight}\n")

    print(f"Generated {filename} with {len(edges)} edges")

# Generate 10K vertex graph with average degree 10
generate_random_graph(10000, 10, "datasets/graph_10000_custom.txt")
```

Run:
```bash
python generate_graph.py
./graph_analytics  # Will automatically detect new graph
```

### Convert from Other Formats

#### From Adjacency Matrix
```python
import numpy as np

def matrix_to_edgelist(matrix_file, output_file):
    matrix = np.loadtxt(matrix_file)
    rows, cols = np.where(matrix > 0)

    with open(output_file, 'w') as f:
        for i, j in zip(rows, cols):
            if i < j:  # Avoid duplicates (undirected graph)
                f.write(f"{i} {j} {matrix[i, j]}\n")

matrix_to_edgelist("adjacency_matrix.txt", "datasets/graph_from_matrix.txt")
```

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

**Error:**
```
CUDA error: out of memory
```

**Solutions:**
- Use smaller graphs
- Reduce block size in kernel launches
- Check GPU memory usage: `nvidia-smi`
- Free GPU memory before running:
  ```bash
  nvidia-smi --gpu-reset
  ```

#### 2. Compilation Errors

**Error:**
```
nvcc fatal: Cannot find compiler 'cl.exe'
```

**Solution (Windows):**
- Install Visual Studio with C++ tools
- Add MSVC to PATH:
  ```batch
  set PATH=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.xx.xxxxx\bin\Hostx64\x64;%PATH%
  ```

**Error:**
```
error: identifier "__shfl_down_sync" is undefined
```

**Solution:**
- Your GPU may not support compute capability 6.0+
- Check GPU capability: `nvidia-smi --query-gpu=compute_cap --format=csv`
- Update CUDA toolkit to 11.0+

#### 3. Incorrect Results

**Issue:** BFS/SSSP/CC results don't match CPU baseline

**Debug Steps:**
1. Enable CUDA error checking:
   ```cpp
   #define CUDA_CHECK(call) \
       do { \
           cudaError_t err = call; \
           if (err != cudaSuccess) { \
               fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                       __FILE__, __LINE__, cudaGetErrorString(err)); \
               exit(EXIT_FAILURE); \
           } \
       } while(0)
   ```

2. Run with CUDA-MEMCHECK:
   ```bash
   cuda-memcheck ./graph_analytics
   ```

3. Check graph file format (ensure no duplicate edges, valid vertex IDs)

#### 4. Performance Lower Than Expected

**Issue:** GPU slower than CPU or slower than reported benchmarks

**Checks:**
1. Verify GPU is being used:
   ```bash
   nvidia-smi dmon -s u
   # Should show GPU utilization during execution
   ```

2. Check power mode:
   ```bash
   nvidia-smi -q -d POWER
   ```

3. Ensure release build (`-O3` flag)

4. Close other GPU applications

5. Warm up GPU before benchmarking:
   ```cpp
   // Add before timing
   cudaFree(0);  // Initialize CUDA context
   ```

### Performance Tuning

#### Adjust Block Size

Edit kernel launch configurations in source files:

```cpp
// In bfs_gpu_phase3b.cu
#define BLOCK_SIZE 256  // Try 128, 256, 512, 1024

// Recompile after changing
```

#### Disable GPU ECC (if supported)

ECC memory reduces performance:
```bash
sudo nvidia-smi -e 0  # Disable ECC
sudo reboot
```

#### Monitor GPU Performance

```bash
# Watch GPU usage in real-time
watch -n 0.5 nvidia-smi

# Profile with nvprof
nvprof ./graph_analytics

# Detailed profiling with Nsight Compute
ncu --set full ./graph_analytics
```

## Advanced Usage

### Integration into Your Project

```cpp
// your_project.cpp
#include "graph-analytics/src/core/graph.h"
#include "graph-analytics/src/gpu/phase3/bfs_gpu_phase3b.cu"

void your_function() {
    Graph g;
    g.loadFromFile("your_graph.txt");

    std::vector<int> distances(g.numVertices);
    bfs_gpu_phase3b(g.numVertices, g.numEdges,
                    g.rowOffsets.data(), g.colIndices.data(),
                    0, distances.data());

    // Use distances...
}
```

### Batch Processing Multiple Sources

```cpp
std::vector<std::vector<int>> all_distances;

for (int source = 0; source < 10; source++) {
    std::vector<int> distances(g.numVertices);
    bfs_gpu_phase3b(g.numVertices, g.numEdges,
                    g.rowOffsets.data(), g.colIndices.data(),
                    source, distances.data());
    all_distances.push_back(distances);
}
```

## Getting Help

- **Issues**: https://github.com/Harigithub11/GPU-Accelerated-Graph-Analytics-System/issues
- **Email**: enguvahari@gmail.com
- **Documentation**: See README.md and ARCHITECTURE.md

---

**Happy Graph Analytics!** 🚀
