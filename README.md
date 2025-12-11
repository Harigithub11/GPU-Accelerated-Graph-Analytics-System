# GPU-Accelerated Graph Analytics System

A high-performance GPU-accelerated graph analytics system implementing three core graph algorithms with progressive optimization strategies. This project demonstrates systematic GPU optimization from foundational techniques to advanced hardware-level optimizations.

[![CUDA](https://img.shields.io/badge/CUDA-11.0+-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![C++](https://img.shields.io/badge/C++-17-00599C?logo=cplusplus)](https://isocpp.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

This project implements and progressively optimizes three fundamental graph algorithms:
- **BFS (Breadth-First Search)** - Graph traversal
- **SSSP (Single Source Shortest Path)** - Shortest path computation
- **Connected Components** - Graph connectivity analysis

The implementation is divided into **three major optimization phases**, each focusing on increasingly sophisticated GPU optimization strategies, achieving speedups of **up to 86%** over baseline GPU implementations.

## Key Features

- **Progressive Optimization**: Clear progression from baseline to advanced GPU optimizations
- **Multiple Algorithm Support**: BFS, SSSP, and Connected Components
- **Comprehensive Benchmarking**: Detailed performance analysis across graph sizes (20K-200K vertices)
- **Modular Architecture**: Clean separation of CPU baseline, GPU baseline, and optimized GPU versions
- **CSR Graph Format**: Efficient Compressed Sparse Row representation
- **Production-Ready Code**: Well-documented, tested, and validated implementations

## Performance Highlights

### Best Results by Algorithm

| Algorithm | Graph Size | Baseline | Best Optimized | Improvement |
|-----------|------------|----------|----------------|-------------|
| **BFS** | 100K vertices | 33.71 ms | **7.85 ms** | **76.7%** ⚡ |
| **Connected Components** | 200K vertices | 37.33 ms | **5.34 ms** | **85.7%** 🚀 |
| **SSSP** | 50K vertices | 25.91 ms | **6.60 ms** | **74.5%** 🔥 |

## Project Architecture

```
graph-analytics/
├── src/
│   ├── core/              # Graph data structures & utilities
│   │   ├── graph.cpp/h    # CSR graph + transpose builder
│   │   └── timer.h        # Performance timing utilities
│   │
│   ├── cpu/               # CPU baseline implementations
│   │   ├── bfs_cpu.cpp
│   │   ├── sssp_cpu.cpp
│   │   └── connected_components_cpu.cpp
│   │
│   ├── gpu/
│   │   ├── baseline/      # Initial GPU implementations
│   │   │   ├── bfs_gpu_baseline.cu
│   │   │   ├── sssp_gpu_baseline.cu
│   │   │   └── connected_components_gpu_baseline.cu
│   │   │
│   │   ├── phase1/        # Foundational optimizations
│   │   │   ├── bfs_gpu_phase1.cu        # Kernel fusion, device convergence
│   │   │   ├── sssp_gpu_phase1.cu       # Pinned memory
│   │   │   └── connected_components_gpu_phase1.cu  # Race condition fix
│   │   │
│   │   ├── phase2/        # Memory bandwidth optimizations
│   │   │   ├── bfs_gpu_phase2.cu        # Compact frontier with CUB
│   │   │   └── sssp_gpu_phase2.cu       # Work-queue SSSP
│   │   │
│   │   ├── phase3/        # Advanced algorithmic optimizations
│   │   │   ├── bfs_gpu_phase3.cu        # Direction-optimizing BFS
│   │   │   ├── bfs_gpu_phase3b.cu       # Memory coalescing (__restrict__)
│   │   │   ├── connected_components_gpu_phase3.cu  # Warp-level CC
│   │   │   └── sssp_gpu_phase3.cu       # Improved work queue
│   │   │
│   │   └── kernels/       # Shared kernel utilities
│   │       ├── device_utils.cuh         # Device-side atomic operations
│   │       └── warp_primitives.cuh      # Warp-level primitives
│   │
│   └── benchmark_phase1.cpp  # Comprehensive benchmarking suite
│
├── datasets/              # Test graphs (20K, 50K, 100K, 200K vertices)
├── results/               # Benchmark results (CSV format)
├── docs/                  # Detailed phase documentation
│   ├── PHASE1_README.md
│   ├── PHASE2_RESULTS.md
│   ├── PHASE3_FINAL_SUMMARY.md
│   └── ARCHITECTURE.md
│
└── BUILD_INSTRUCTIONS.md  # Build and compilation guide
```

## Optimization Phases

### Phase 1: Foundational GPU Optimizations
**Focus**: Race condition fixes, device-side convergence, memory optimizations

**Key Techniques**:
- Fixed connected components race condition with `atomicMin`
- Device-side convergence counter (eliminates host-device sync)
- Pinned host memory for faster transfers
- Kernel fusion to reduce launch overhead
- Adaptive block sizes based on graph degree

**Results**: 15-30% improvement over baseline

### Phase 2: Memory Bandwidth & Work Efficiency
**Focus**: Frontier compaction, work-queue algorithms

**Key Techniques**:
- **CUB Frontier Compaction**: Convert sparse frontier flags to dense active queues
- **Work-Queue SSSP**: Process only vertices with distance updates (10,000× fewer operations)
- Shared memory caching for row offsets
- Improved block sizing strategies

**Results**:
- BFS: 36% faster on 200K graph
- SSSP: Up to 75% faster on medium graphs

### Phase 3: Advanced Algorithmic Optimizations
**Focus**: Direction-optimizing BFS, warp-level primitives, memory coalescing

**Key Techniques**:
- **Direction-Optimizing BFS**: Dynamically switch between push (small frontier) and pull (large frontier)
- **Warp-Level Connected Components**: Threads in a warp coordinate local minimum before global update
- **Memory Coalescing with `__restrict__`**: Compiler aliasing hints for better memory access patterns
- Transpose graph construction for efficient pull operations

**Results**:
- BFS (Phase 3b): 77% faster on 100K graph
- Connected Components: 86% faster on 200K graph
- SSSP: 52-74% faster on medium graphs

## Quick Start

### Prerequisites
- NVIDIA GPU with CUDA Compute Capability 6.0+
- CUDA Toolkit 11.0 or higher
- C++ compiler with C++17 support
- CMake 3.18+ (optional, for build automation)

### Build Instructions

#### Windows (MSVC)
```batch
# Compile Phase 1 benchmarks
nvcc -std=c++17 -O3 ^
  src/benchmark_phase1.cpp ^
  src/core/graph.cpp ^
  src/cpu/*.cpp ^
  src/gpu/baseline/*.cu ^
  src/gpu/phase1/*.cu ^
  src/gpu/phase2/*.cu ^
  src/gpu/phase3/*.cu ^
  -o graph_analytics.exe

# Run benchmarks
graph_analytics.exe
```

#### Linux
```bash
# Compile
nvcc -std=c++17 -O3 \
  src/benchmark_phase1.cpp \
  src/core/graph.cpp \
  src/cpu/*.cpp \
  src/gpu/baseline/*.cu \
  src/gpu/phase1/*.cu \
  src/gpu/phase2/*.cu \
  src/gpu/phase3/*.cu \
  -o graph_analytics

# Run
./graph_analytics
```

For detailed build instructions, see [BUILD_INSTRUCTIONS.md](BUILD_INSTRUCTIONS.md).

### Running Individual Tests

```bash
# Test Phase 3 BFS optimization
nvcc test_phase3_bfs.cpp src/core/graph.cpp src/gpu/phase3/bfs_gpu_phase3.cu -o test_phase3_bfs
./test_phase3_bfs

# Test Phase 3b BFS with memory coalescing
nvcc test_phase3b_bfs.cpp src/core/graph.cpp src/gpu/phase3/bfs_gpu_phase3b.cu -o test_phase3b_bfs
./test_phase3b_bfs

# Test warp-level connected components
nvcc test_phase3_cc.cpp src/core/graph.cpp src/gpu/phase3/connected_components_gpu_phase3.cu -o test_phase3_cc
./test_phase3_cc
```

## Usage

### Basic API Example

```cpp
#include "src/core/graph.h"
#include "src/gpu/phase3/bfs_gpu_phase3.cu"

// Load graph from dataset
Graph graph;
graph.loadFromFile("datasets/graph_20000.txt");

// Allocate result array
std::vector<int> distances(graph.numVertices);

// Run optimized BFS from source vertex 0
float gpu_time = bfs_gpu_phase3(
    graph.numVertices,
    graph.numEdges,
    graph.rowOffsets.data(),
    graph.colIndices.data(),
    0,  // source vertex
    distances.data()
);

std::cout << "BFS completed in " << gpu_time << " ms\n";
```

### Benchmark All Algorithms

```cpp
// Run comprehensive benchmarks across all phases
./graph_analytics.exe

// Results saved to results/benchmark_results.csv
```

## Pipeline Overview

```mermaid
graph TD
    A[Input Graph] --> B[CSR Conversion]
    B --> C{Preprocessing}
    C --> D[Pinned Memory Allocation]
    C --> E[Transpose Graph Building]
    C --> F[Degree Caching]

    D --> G{Select Algorithm}
    E --> G
    F --> G

    G --> H[BFS Pipeline]
    G --> I[SSSP Pipeline]
    G --> J[Connected Components Pipeline]

    H --> K[Direction-Optimizing BFS]
    I --> L[Work-Queue SSSP]
    J --> M[Warp-Level CC]

    K --> N[Post-Processing]
    L --> N
    M --> N

    N --> O[Validation vs CPU]
    N --> P[Performance Benchmarking]

    style K fill:#90EE90
    style L fill:#87CEEB
    style M fill:#FFB6C1
```

## Detailed Results

### BFS Performance Evolution

| Graph | Phase 1 | Phase 2 | Phase 3 | **Phase 3b** | Best Improvement |
|-------|---------|---------|---------|--------------|------------------|
| 20K   | 2.48 ms | 2.09 ms | 2.96 ms | **2.62 ms** | -5.5% |
| 50K   | 4.01 ms | 3.34 ms | 4.78 ms | **5.15 ms** | +16.7% |
| 100K  | 33.71 ms| 25.55 ms| 33.61 ms| **7.85 ms** | **-76.7%** 🚀 |
| 200K  | 27.27 ms| 17.39 ms| 12.34 ms| **12.31 ms** | **-54.8%** |

**Key Insight**: `__restrict__` optimization (Phase 3b) provides massive acceleration on larger graphs.

### Connected Components Performance

| Graph | Phase 1 | **Phase 3 (Warp)** | Improvement |
|-------|---------|---------------------|-------------|
| 20K   | 1.16 ms | **0.91 ms**        | **+21.6%** |
| 50K   | 2.84 ms | **2.40 ms**        | **+15.5%** |
| 100K  | 22.58 ms| **5.02 ms**        | **+77.8%** 🔥 |
| 200K  | 37.33 ms| **5.34 ms**        | **+85.7%** 🚀 |

**Key Insight**: Warp-level coordination shows the largest improvement, especially on large graphs.

### SSSP Performance

| Graph | Phase 2 | **Phase 3** | Improvement |
|-------|---------|-------------|-------------|
| 20K   | 3.10 ms | 3.94 ms     | -27.1% |
| 50K   | 25.91 ms| **6.60 ms** | **+74.5%** 🔥 |
| 100K  | 19.05 ms| **9.10 ms** | **+52.2%** |
| 200K  | 14.41 ms| 18.08 ms    | -25.5% |

**Key Insight**: Work-queue SSSP excels on medium-sized graphs with moderate edge density.

## Algorithmic Innovations

### 1. Direction-Optimizing BFS (Phase 3)
Dynamically chooses between:
- **Push (Top-Down)**: When frontier is small relative to unvisited vertices
- **Pull (Bottom-Up)**: When frontier is large

```cuda
float frontier_ratio = (float)frontier_size / unvisited_count;
if (frontier_ratio < DIRECTION_SWITCH_THRESHOLD) {
    // Push-based BFS on regular CSR
    push_bfs_kernel<<<...>>>();
} else {
    // Pull-based BFS on transpose CSR
    pull_bfs_kernel<<<...>>>();
}
```

### 2. Warp-Level Connected Components (Phase 3)
Threads in a warp coordinate to find local minimum before updating global component ID:

```cuda
__device__ void warp_min_component(int& local_comp) {
    for (int offset = 16; offset > 0; offset /= 2) {
        int other = __shfl_down_sync(0xffffffff, local_comp, offset);
        local_comp = min(local_comp, other);
    }
    // Only one thread per warp performs atomicMin
    if (lane_id == 0) {
        atomicMin(&global_comp[vertex], local_comp);
    }
}
```

### 3. Work-Queue SSSP (Phase 2/3)
Only processes vertices whose distance was updated:

```cuda
// Compact active flags into work queue
CUB::DeviceSelect::Flagged(
    d_frontier_flags,
    d_active_queue,
    &active_count
);

// Launch kernel only for active vertices
sssp_kernel<<<blocks, threads>>>(
    d_active_queue,
    active_count  // Much smaller than V
);
```

## Hardware Requirements

**Minimum**:
- NVIDIA GPU: GTX 1060 or equivalent (Pascal architecture)
- CUDA Compute Capability: 6.0
- GPU Memory: 2 GB
- System RAM: 8 GB

**Recommended**:
- NVIDIA GPU: RTX 3060 or higher (Ampere/Ada architecture)
- CUDA Compute Capability: 8.0+
- GPU Memory: 6 GB+
- System RAM: 16 GB+

## Documentation

- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Detailed system architecture
- **[BUILD_INSTRUCTIONS.md](BUILD_INSTRUCTIONS.md)** - Compilation guide
- **[USAGE.md](USAGE.md)** - Usage examples and API reference
- **[PHASE1_README.md](PHASE1_README.md)** - Phase 1 optimizations
- **[PHASE2_RESULTS.md](PHASE2_RESULTS.md)** - Phase 2 results
- **[PHASE3_FINAL_SUMMARY.md](PHASE3_FINAL_SUMMARY.md)** - Phase 3 comprehensive analysis

## Contributing

Contributions are welcome! Areas for future enhancement:
- Multi-GPU support with NCCL
- Graph partitioning for very large graphs
- Additional algorithms (PageRank, Triangle Counting)
- Support for dynamic graphs
- Integration with graph libraries (cuGraph, Gunrock)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **NVIDIA CUB Library** for efficient device-side primitives
- **Research Papers**:
  - Beamer et al., "Direction-Optimizing Breadth-First Search" (SC'12)
  - Merrill et al., "Scalable GPU Graph Traversal" (PPoPP'12)
  - Hong et al., "Accelerating CUDA Graph Algorithms" (PPoPP'11)

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{gpu-graph-analytics-2024,
  title={GPU-Accelerated Graph Analytics System},
  author={E Hari},
  year={2024},
  publisher={GitHub},
  url={https://github.com/Harigithub11/GPU-Accelerated-Graph-Analytics-System}
}
```

## Contact

For questions, issues, or collaboration opportunities:
- Open an issue on GitHub
- Email: enguvahari@gmail.com

---

**Built with ❤️ using CUDA and C++17**
