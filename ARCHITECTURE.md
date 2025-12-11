# System Architecture

## Table of Contents
1. [Overview](#overview)
2. [Software Architecture](#software-architecture)
3. [Hardware-Level Architecture](#hardware-level-architecture)
4. [Algorithmic Architecture](#algorithmic-architecture)
5. [Data Flow Diagrams](#data-flow-diagrams)
6. [Memory Architecture](#memory-architecture)

## Overview

The GPU-Accelerated Graph Analytics System follows a layered architecture with clear separation between CPU baseline implementations, GPU baseline implementations, and progressively optimized GPU kernels across three phases.

## Software Architecture

### Directory Structure

```
graph-analytics/
│
├── src/
│   ├── core/                          # Core data structures and utilities
│   │   ├── graph.h                    # Graph class interface
│   │   ├── graph.cpp                  # CSR graph implementation
│   │   │                              # - loadFromFile()
│   │   │                              # - buildTranspose() (Phase 3)
│   │   │                              # - Memory allocation helpers
│   │   └── timer.h                    # High-precision timing utilities
│   │
│   ├── cpu/                           # CPU baseline implementations
│   │   ├── bfs_cpu.cpp                # Sequential BFS (validation reference)
│   │   ├── sssp_cpu.cpp               # Dijkstra's algorithm
│   │   └── connected_components_cpu.cpp # Union-find algorithm
│   │
│   ├── gpu/
│   │   ├── baseline/                  # Initial GPU implementations
│   │   │   ├── bfs_gpu_baseline.cu    # Simple parallel BFS
│   │   │   ├── sssp_gpu_baseline.cu   # Parallel Bellman-Ford
│   │   │   └── connected_components_gpu_baseline.cu
│   │   │
│   │   ├── phase1/                    # Phase 1 optimizations
│   │   │   ├── bfs_gpu_phase1.cu
│   │   │   │   • Device-side convergence
│   │   │   │   • Kernel fusion
│   │   │   │   • Pinned memory
│   │   │   ├── sssp_gpu_phase1.cu
│   │   │   │   • Pinned memory transfers
│   │   │   │   • Improved block sizing
│   │   │   └── connected_components_gpu_phase1.cu
│   │   │       • Race condition fix with atomicMin
│   │   │
│   │   ├── phase2/                    # Phase 2 optimizations
│   │   │   ├── bfs_gpu_phase2.cu
│   │   │   │   • CUB frontier compaction
│   │   │   │   • Dense active vertex queues
│   │   │   │   • Shared memory caching
│   │   │   └── sssp_gpu_phase2.cu
│   │   │       • Work-queue algorithm
│   │   │       • CUB DeviceSelect::Flagged
│   │   │       • Fixed atomicMinFloat
│   │   │
│   │   ├── phase3/                    # Phase 3 optimizations
│   │   │   ├── bfs_gpu_phase3.cu
│   │   │   │   • Direction-optimizing BFS
│   │   │   │   • Push/pull switching
│   │   │   │   • Transpose CSR usage
│   │   │   ├── bfs_gpu_phase3b.cu
│   │   │   │   • Memory coalescing with __restrict__
│   │   │   │   • Compiler aliasing optimization
│   │   │   ├── bfs_gpu_phase3_streams.cu
│   │   │   │   • CUDA streams (experimental)
│   │   │   ├── connected_components_gpu_phase3.cu
│   │   │   │   • Warp-level reduction
│   │   │   │   • Coordinated atomic updates
│   │   │   └── sssp_gpu_phase3.cu
│   │   │       • Improved work-queue policy
│   │   │       • Better queue management
│   │   │
│   │   └── kernels/                   # Shared kernel utilities
│   │       ├── device_utils.cuh       # Device-side helper functions
│   │       │   • atomicMinFloat
│   │       │   • Convergence counters
│   │       └── warp_primitives.cuh    # Warp-level operations
│   │           • __shfl_down_sync
│   │           • Warp reduction helpers
│   │
│   ├── benchmark_phase1.cpp           # Comprehensive benchmarking suite
│   │   • CSV export
│   │   • Cross-phase comparison
│   │   • Validation against CPU
│   │
│   └── main.cpp                       # Entry point (legacy)
│
├── datasets/                          # Test graph datasets
│   ├── graph_20000.txt               # 20K vertices, ~100K edges
│   ├── graph_50000.txt               # 50K vertices, ~250K edges
│   ├── graph_100000.txt              # 100K vertices, ~500K edges
│   └── graph_200000.txt              # 200K vertices, ~1M edges
│
├── results/                           # Benchmark output
│   └── benchmark_results.csv         # Performance data
│
└── docs/                              # Documentation
    ├── PHASE1_README.md
    ├── PHASE2_RESULTS.md
    ├── PHASE3_FINAL_SUMMARY.md
    └── ARCHITECTURE.md (this file)
```

### Component Interaction Diagram

```mermaid
graph TB
    subgraph "Application Layer"
        BENCH[benchmark_phase1.cpp]
        MAIN[main.cpp]
    end

    subgraph "Core Layer"
        GRAPH[graph.cpp/h]
        TIMER[timer.h]
    end

    subgraph "CPU Algorithms"
        BFS_CPU[bfs_cpu.cpp]
        SSSP_CPU[sssp_cpu.cpp]
        CC_CPU[connected_components_cpu.cpp]
    end

    subgraph "GPU Baseline"
        BFS_BASE[bfs_gpu_baseline.cu]
        SSSP_BASE[sssp_gpu_baseline.cu]
        CC_BASE[connected_components_gpu_baseline.cu]
    end

    subgraph "GPU Phase 1"
        BFS_P1[bfs_gpu_phase1.cu]
        SSSP_P1[sssp_gpu_phase1.cu]
        CC_P1[connected_components_gpu_phase1.cu]
    end

    subgraph "GPU Phase 2"
        BFS_P2[bfs_gpu_phase2.cu]
        SSSP_P2[sssp_gpu_phase2.cu]
    end

    subgraph "GPU Phase 3"
        BFS_P3[bfs_gpu_phase3.cu]
        BFS_P3B[bfs_gpu_phase3b.cu]
        CC_P3[connected_components_gpu_phase3.cu]
        SSSP_P3[sssp_gpu_phase3.cu]
    end

    subgraph "Kernel Utilities"
        DEV_UTILS[device_utils.cuh]
        WARP_PRIM[warp_primitives.cuh]
    end

    BENCH --> GRAPH
    BENCH --> TIMER
    BENCH --> BFS_CPU
    BENCH --> SSSP_CPU
    BENCH --> CC_CPU
    BENCH --> BFS_BASE
    BENCH --> BFS_P1
    BENCH --> BFS_P2
    BENCH --> BFS_P3
    BENCH --> BFS_P3B
    BENCH --> SSSP_BASE
    BENCH --> SSSP_P1
    BENCH --> SSSP_P2
    BENCH --> SSSP_P3
    BENCH --> CC_BASE
    BENCH --> CC_P1
    BENCH --> CC_P3

    BFS_P2 --> DEV_UTILS
    BFS_P3 --> DEV_UTILS
    BFS_P3B --> DEV_UTILS
    SSSP_P2 --> DEV_UTILS
    SSSP_P3 --> DEV_UTILS
    CC_P3 --> WARP_PRIM
    CC_P3 --> DEV_UTILS

    style BENCH fill:#FFD700
    style GRAPH fill:#90EE90
    style BFS_P3B fill:#FF6B6B
    style CC_P3 fill:#4ECDC4
    style SSSP_P3 fill:#95E1D3
```

## Hardware-Level Architecture

### GPU Execution Model

```mermaid
graph TB
    subgraph "Host (CPU)"
        HOST_MEM[Host Memory]
        HOST_CODE[Host Code]
    end

    subgraph "Device (GPU)"
        subgraph "Global Memory (6-24 GB)"
            CSR[CSR Graph Data<br/>rowOffsets, colIndices]
            TRANSPOSE[Transpose CSR<br/>Phase 3]
            FRONTIER[Frontier Arrays/<br/>Work Queues]
            RESULTS[Distance/Label Arrays]
        end

        subgraph "Streaming Multiprocessors (SMs)"
            subgraph "SM 1"
                WARP1[Warp 1<br/>32 threads]
                WARP2[Warp 2<br/>32 threads]
                SMEM1[Shared Memory<br/>48-96 KB]
                L1_1[L1 Cache]
            end

            subgraph "SM 2"
                WARP3[Warp 3<br/>32 threads]
                WARP4[Warp 4<br/>32 threads]
                SMEM2[Shared Memory<br/>48-96 KB]
                L1_2[L1 Cache]
            end

            subgraph "SM N"
                WARPN[Warp N<br/>32 threads]
                SMEMN[Shared Memory]
                L1_N[L1 Cache]
            end
        end

        L2[L2 Cache<br/>4-40 MB]
    end

    HOST_CODE -->|cudaMemcpy| CSR
    HOST_CODE -->|Kernel Launch| WARP1
    HOST_CODE -->|Kernel Launch| WARP3
    HOST_CODE -->|Kernel Launch| WARPN

    CSR --> L2
    TRANSPOSE --> L2
    FRONTIER --> L2
    RESULTS --> L2

    L2 --> L1_1
    L2 --> L1_2
    L2 --> L1_N

    L1_1 --> WARP1
    L1_1 --> WARP2
    L1_2 --> WARP3
    L1_2 --> WARP4
    L1_N --> WARPN

    WARP1 --> SMEM1
    WARP2 --> SMEM1
    WARP3 --> SMEM2
    WARP4 --> SMEM2
    WARPN --> SMEMN

    RESULTS -->|cudaMemcpy| HOST_MEM

    style CSR fill:#FFE5B4
    style FRONTIER fill:#B4D7FF
    style L2 fill:#D4AF37
    style SMEM1 fill:#98FB98
    style SMEM2 fill:#98FB98
    style SMEMN fill:#98FB98
```

### Hardware Component Roles

| Component | Role in Graph Analytics | Key Optimizations |
|-----------|-------------------------|-------------------|
| **Streaming Multiprocessors (SMs)** | Execute BFS/SSSP/CC kernels in parallel | Phase 1: Adaptive block sizing<br/>Phase 2: Occupancy tuning |
| **Warp Schedulers** | Schedule 32-thread warps for execution | Phase 3: Warp-level CC coordination |
| **Global Memory** | Store CSR graph, frontiers, queues | Phase 1: Pinned memory<br/>Phase 3b: `__restrict__` coalescing |
| **Shared Memory** | Cache frequently accessed data (row offsets) | Phase 2: Row offset caching |
| **L2 Cache** | Cache graph topology data | Transparent hardware caching |
| **L1 Cache** | Cache edge data during traversal | Phase 3b: Improved hit rate with coalescing |
| **PCIe Link** | Host-Device data transfer | Phase 1: Minimize with pinned memory |

## Algorithmic Architecture

### Phase Evolution Overview

```mermaid
graph LR
    subgraph "Baseline"
        B1[Simple Parallel BFS]
        B2[Parallel Bellman-Ford]
        B3[Parallel Label Propagation]
    end

    subgraph "Phase 1"
        P1_1[Device Convergence]
        P1_2[Kernel Fusion]
        P1_3[atomicMin Fix]
    end

    subgraph "Phase 2"
        P2_1[CUB Compaction]
        P2_2[Work-Queue SSSP]
        P2_3[Shared Memory]
    end

    subgraph "Phase 3"
        P3_1[Direction-Optimizing BFS]
        P3_2[Warp-Level CC]
        P3_3[__restrict__ Memory]
    end

    B1 --> P1_1
    P1_1 --> P2_1
    P2_1 --> P3_1

    B2 --> P1_2
    P1_2 --> P2_2
    P2_2 --> P3_3

    B3 --> P1_3
    P1_3 --> P3_2

    style P3_1 fill:#90EE90
    style P3_2 fill:#FFB6C1
    style P3_3 fill:#87CEEB
```

### BFS Architecture Evolution

```mermaid
graph TD
    START[BFS Start] --> BASELINE{Baseline}
    BASELINE --> PUSH1[Push-Only BFS<br/>Dense Frontier Array]

    PUSH1 --> PHASE1{Phase 1}
    PHASE1 --> FUSED[Kernel Fusion<br/>Device Convergence]

    FUSED --> PHASE2{Phase 2}
    PHASE2 --> COMPACT[CUB Frontier Compaction<br/>Sparse Active Queue]

    COMPACT --> PHASE3{Phase 3}
    PHASE3 --> DIRECTION[Direction-Optimizing]

    DIRECTION --> CHECK{Frontier Ratio}
    CHECK -->|Small| PUSH[Push on CSR]
    CHECK -->|Large| PULL[Pull on Transpose]

    PUSH --> PHASE3B
    PULL --> PHASE3B

    PHASE3B[Phase 3b<br/>__restrict__ Optimization]
    PHASE3B --> FINAL[Best Performance]

    style BASELINE fill:#FFE5B4
    style PHASE1 fill:#B4D7FF
    style PHASE2 fill:#D4AF37
    style PHASE3 fill:#98FB98
    style FINAL fill:#FF6B6B
```

### Connected Components Architecture

```mermaid
graph TD
    START[CC Start] --> BASELINE[Baseline CC<br/>Simple Label Propagation]
    BASELINE --> RACE[Race Condition Issues]

    RACE --> PHASE1[Phase 1: atomicMin Fix]
    PHASE1 --> CORRECT[Correct but Many Atomics]

    CORRECT --> PHASE3[Phase 3: Warp-Level Optimization]

    PHASE3 --> WARP_LOAD[Each Thread Loads Neighbor Label]
    WARP_LOAD --> WARP_REDUCE[Warp Reduction<br/>__shfl_down_sync]
    WARP_REDUCE --> WARP_MIN[Warp-Local Minimum]
    WARP_MIN --> SINGLE_ATOMIC[Single atomicMin per Warp]

    SINGLE_ATOMIC --> BEST[86% Improvement on 200K]

    style RACE fill:#FF6B6B
    style PHASE1 fill:#FFD700
    style PHASE3 fill:#90EE90
    style BEST fill:#4ECDC4
```

### SSSP Architecture Evolution

```mermaid
graph TD
    START[SSSP Start] --> BASELINE[Baseline Bellman-Ford<br/>V iterations worst case]
    BASELINE --> SLOW[Processes all V vertices<br/>every iteration]

    SLOW --> PHASE2[Phase 2: Work-Queue]
    PHASE2 --> QUEUE_INIT[Initialize with source only]

    QUEUE_INIT --> RELAX[Relax Edges]
    RELAX --> UPDATE{Distance Updated?}
    UPDATE -->|Yes| FLAG[Set Frontier Flag]
    UPDATE -->|No| SKIP[Skip Vertex]

    FLAG --> COMPACT[CUB Frontier Compaction]
    SKIP --> COMPACT

    COMPACT --> NEXT_QUEUE[Next Work Queue<br/>Much smaller than V]
    NEXT_QUEUE --> CHECK{Queue Empty?}
    CHECK -->|No| RELAX
    CHECK -->|Yes| DONE[Complete]

    DONE --> PHASE3[Phase 3: Improved Policy]
    PHASE3 --> BETTER[Better Queue Management<br/>74% faster on 50K]

    style SLOW fill:#FF6B6B
    style COMPACT fill:#FFD700
    style BETTER fill:#90EE90
```

## Data Flow Diagrams

### Complete System Pipeline

```mermaid
graph TB
    INPUT[Graph Dataset<br/>graph_N.txt] --> PARSE[Parse Edge List]
    PARSE --> CSR_BUILD[Build CSR Format<br/>rowOffsets, colIndices]

    CSR_BUILD --> PREPROCESS{Preprocessing Phase}

    PREPROCESS --> PIN[Allocate Pinned Memory<br/>Phase 1]
    PREPROCESS --> TRANS[Build Transpose CSR<br/>Phase 3]
    PREPROCESS --> DEGREE[Cache Vertex Degrees<br/>Phase 3]

    PIN --> TRANSFER[cudaMemcpy to Device]
    TRANS --> TRANSFER
    DEGREE --> TRANSFER

    TRANSFER --> SELECT{Algorithm Selection}

    SELECT --> BFS[BFS Pipeline]
    SELECT --> SSSP[SSSP Pipeline]
    SELECT --> CC[CC Pipeline]

    BFS --> BFS_KERNEL[Direction-Optimizing BFS Kernel<br/>Phase 3b]
    SSSP --> SSSP_KERNEL[Work-Queue SSSP Kernel<br/>Phase 3]
    CC --> CC_KERNEL[Warp-Level CC Kernel<br/>Phase 3]

    BFS_KERNEL --> COPY_BACK[cudaMemcpy to Host]
    SSSP_KERNEL --> COPY_BACK
    CC_KERNEL --> COPY_BACK

    COPY_BACK --> VALIDATE[Validate vs CPU Baseline]
    VALIDATE --> BENCHMARK[Record Performance<br/>CUDA Events]
    BENCHMARK --> EXPORT[Export CSV Results]

    style INPUT fill:#FFE5B4
    style CSR_BUILD fill:#B4D7FF
    style BFS_KERNEL fill:#90EE90
    style SSSP_KERNEL fill:#87CEEB
    style CC_KERNEL fill:#FFB6C1
    style EXPORT fill:#FFD700
```

### BFS Detailed Data Flow (Phase 3b)

```mermaid
graph LR
    subgraph "Host"
        H_GRAPH[Graph Data<br/>std::vector]
        H_RESULT[Distance Array<br/>std::vector]
    end

    subgraph "Device Memory"
        D_ROW[d_rowOffsets<br/>int*]
        D_COL[d_colIndices<br/>int*]
        D_TRANS_ROW[d_transpose_rowOffsets<br/>int*]
        D_TRANS_COL[d_transpose_colIndices<br/>int*]
        D_DIST[d_distances<br/>int*]
        D_FRONT[d_frontier<br/>int*]
        D_UNVISITED[d_unvisited_count<br/>int*]
    end

    subgraph "GPU Kernel Execution"
        INIT[Initialize Kernel<br/>source distance = 0]
        LOOP{BFS Loop}
        RATIO[Compute frontier_ratio]
        DECIDE{frontier_ratio < threshold?}
        PUSH_K[Push Kernel<br/>Top-Down on CSR]
        PULL_K[Pull Kernel<br/>Bottom-Up on Transpose]
        CONVERGE{Converged?}
    end

    H_GRAPH -->|cudaMemcpy| D_ROW
    H_GRAPH -->|cudaMemcpy| D_COL
    H_GRAPH -->|Build & Copy| D_TRANS_ROW
    H_GRAPH -->|Build & Copy| D_TRANS_COL

    D_ROW --> INIT
    D_COL --> INIT
    INIT --> D_DIST
    INIT --> D_FRONT

    D_DIST --> LOOP
    D_FRONT --> LOOP
    LOOP --> RATIO
    RATIO --> DECIDE

    DECIDE -->|Yes| PUSH_K
    DECIDE -->|No| PULL_K

    PUSH_K --> D_DIST
    PULL_K --> D_DIST
    PUSH_K --> D_FRONT
    PULL_K --> D_FRONT

    D_DIST --> CONVERGE
    D_FRONT --> CONVERGE
    CONVERGE -->|No| LOOP
    CONVERGE -->|Yes| H_RESULT

    D_DIST -->|cudaMemcpy| H_RESULT

    style PUSH_K fill:#90EE90
    style PULL_K fill:#87CEEB
    style H_RESULT fill:#FFD700
```

## Memory Architecture

### Memory Hierarchy and Access Patterns

```mermaid
graph TB
    subgraph "Host (CPU)"
        PINNED[Pinned Memory<br/>Fast PCIe Transfer<br/>Phase 1 Optimization]
        PAGEABLE[Pageable Memory<br/>Baseline]
    end

    subgraph "Device (GPU)"
        subgraph "Global Memory"
            CSR[CSR Arrays<br/>Read-Only<br/>Coalesced Access]
            TRANS[Transpose CSR<br/>Phase 3<br/>Pull BFS Only]
            WORK[Work Queues<br/>Read/Write<br/>CUB Compacted]
            RESULTS[Result Arrays<br/>Write-Heavy<br/>Atomic Operations]
        end

        subgraph "Shared Memory (Per SM)"
            ROW_CACHE[Row Offset Cache<br/>Phase 2<br/>Reduces Global Reads]
            WARP_LOCAL[Warp-Local Data<br/>Phase 3 CC<br/>Reduction Results]
        end

        subgraph "Registers (Per Thread)"
            LOCAL[Thread-Local Variables<br/>Vertex ID, Distance, etc.]
        end
    end

    PINNED -->|Fast Transfer| CSR
    PINNED -->|Fast Transfer| TRANS
    PAGEABLE -->|Slow Transfer| CSR

    CSR --> ROW_CACHE
    CSR --> LOCAL
    TRANS --> LOCAL
    WORK --> LOCAL

    LOCAL --> WARP_LOCAL
    WARP_LOCAL --> RESULTS

    LOCAL -->|Atomic Updates| RESULTS

    RESULTS -->|cudaMemcpy| PINNED

    style PINNED fill:#90EE90
    style CSR fill:#FFE5B4
    style ROW_CACHE fill:#87CEEB
    style WARP_LOCAL fill:#FFB6C1
    style RESULTS fill:#FFD700
```

### Memory Access Patterns by Phase

| Phase | Memory Optimization | Access Pattern | Impact |
|-------|---------------------|----------------|--------|
| **Baseline** | None | Uncoalesced global reads | High latency, low bandwidth |
| **Phase 1** | Pinned memory | Faster host-device transfer | 10-15% faster transfers |
| **Phase 2** | Shared memory caching | Cache row offsets | Reduced global memory reads |
| **Phase 3** | Transpose + coalescing | Sequential memory access | 77% faster on 100K BFS |
| **Phase 3b** | `__restrict__` keyword | Compiler-optimized loads | Better L1 cache utilization |

### CSR Memory Layout

```
Vertices: 0   1   2   3   4
          |   |   |   |   |
Edges:
  0 -> 1,2
  1 -> 2,3
  2 -> 3
  3 -> 4
  4 -> 0,1

rowOffsets:  [0, 2, 4, 5, 6, 8]
                |  |  |  |  |
                v  v  v  v  v
colIndices:  [1,2,2,3,3,4,0,1]

Memory Layout (Contiguous):
+---+---+---+---+---+---+
| 0 | 2 | 4 | 5 | 6 | 8 |  rowOffsets (V+1 ints)
+---+---+---+---+---+---+
| 1 | 2 | 2 | 3 | 3 | 4 | 0 | 1 |  colIndices (E ints)
+---+---+---+---+---+---+---+---+
```

### Thread-to-Vertex Mapping

```
BFS/SSSP/CC Kernel Launch:
  Grid:  (numVertices / BLOCK_SIZE) + 1 blocks
  Block: BLOCK_SIZE threads (256 or 512)

Thread-to-Vertex Mapping:
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < numVertices) {
      int start = rowOffsets[tid];
      int end = rowOffsets[tid + 1];
      for (int i = start; i < end; i++) {
          int neighbor = colIndices[i];
          // Process edge tid -> neighbor
      }
  }

Coalesced Access Pattern (Phase 3b):
  Threads 0-31 (warp) read rowOffsets[0-31] consecutively
  → Single memory transaction (128-byte cache line)
```

## Performance Critical Paths

### Bottleneck Analysis by Phase

```mermaid
graph LR
    subgraph "Baseline Bottlenecks"
        B1[Host-Device Sync<br/>Every Iteration]
        B2[Uncoalesced Memory<br/>Poor Bandwidth]
        B3[Race Conditions<br/>Correctness Issues]
    end

    subgraph "Phase 1 Fixes"
        P1_1[Device Convergence<br/>Eliminate Sync]
        P1_2[Pinned Memory<br/>Faster Transfer]
        P1_3[atomicMin<br/>Correct Updates]
    end

    subgraph "Phase 2 Improvements"
        P2_1[Frontier Compaction<br/>Reduce Work]
        P2_2[Work-Queue SSSP<br/>10,000x Fewer Ops]
    end

    subgraph "Phase 3 Breakthroughs"
        P3_1[Direction-Optimizing<br/>Adaptive Algorithm]
        P3_2[Warp Coordination<br/>Fewer Atomics]
        P3_3[__restrict__<br/>Better Coalescing]
    end

    B1 --> P1_1
    B2 --> P1_2
    B3 --> P1_3
    P1_1 --> P2_1
    P1_2 --> P2_1
    P1_3 --> P3_2
    P2_1 --> P3_1
    P2_2 --> P3_3

    style B1 fill:#FF6B6B
    style B2 fill:#FF6B6B
    style B3 fill:#FF6B6B
    style P3_1 fill:#90EE90
    style P3_2 fill:#90EE90
    style P3_3 fill:#90EE90
```

## Scalability Architecture

### Multi-Graph Batch Processing

The system supports batched processing of multiple graphs:

```cpp
// Benchmark loop for multiple graph sizes
for (const auto& dataset : {"20K", "50K", "100K", "200K"}) {
    Graph graph;
    graph.loadFromFile("datasets/graph_" + dataset + ".txt");

    // Run all algorithm phases
    run_bfs_benchmarks(graph);
    run_sssp_benchmarks(graph);
    run_cc_benchmarks(graph);

    // Export results to CSV
    export_results("results/benchmark_" + dataset + ".csv");
}
```

### Future Scalability Enhancements

```mermaid
graph TB
    CURRENT[Current: Single GPU<br/>200K vertices] --> FUTURE1[Multi-GPU with NCCL<br/>10M+ vertices]
    CURRENT --> FUTURE2[Graph Partitioning<br/>Distributed Memory]
    CURRENT --> FUTURE3[Dynamic Graphs<br/>Edge Insertions/Deletions]

    FUTURE1 --> NCCL[NCCL All-Reduce<br/>Frontier Synchronization]
    FUTURE2 --> PART[METIS Partitioning<br/>Minimize Cross-Edges]
    FUTURE3 --> STREAM[CUDA Streams<br/>Overlap Compute/Update]

    style CURRENT fill:#FFE5B4
    style FUTURE1 fill:#90EE90
    style FUTURE2 fill:#87CEEB
    style FUTURE3 fill:#FFB6C1
```

---

## Summary

This architecture achieves high performance through:

1. **Layered Software Design**: Clear separation of concerns, easy to benchmark and compare
2. **Hardware-Aware Optimizations**: Leverages GPU memory hierarchy, warp execution, and atomic operations
3. **Algorithmic Innovations**: Direction-optimizing BFS, work-queue SSSP, warp-level CC
4. **Progressive Optimization**: Each phase builds on previous optimizations
5. **Production Quality**: Validated, benchmarked, and documented

**Key Metrics**:
- **BFS**: 76.7% faster (Phase 3b, 100K graph)
- **Connected Components**: 85.7% faster (Phase 3, 200K graph)
- **SSSP**: 74.5% faster (Phase 3, 50K graph)
