# Build Instructions for Phase 1

## Quick Build (Windows)

### Step 1: Open "x64 Native Tools Command Prompt for VS 2022"
- Press Windows key
- Search for "x64 Native Tools Command Prompt"
- Run as Administrator (optional, but recommended)

### Step 2: Navigate to project directory
```cmd
cd "C:\Hari\SRM\7th Sem\GPU\Project\graph-analytics\graph-analytics"
```

### Step 3: Compile the simple Phase 1 test
```cmd
nvcc -o test_phase1_simple.exe test_phase1_simple.cpp src/gpu/baseline/bfs_gpu_baseline.cu src/gpu/phase1/bfs_gpu_phase1.cu src/cpu/bfs_cpu.cpp src/core/graph.cpp -I. -std=c++17 -Xcompiler "/openmp /EHsc" --generate-code arch=compute_86,code=sm_86
```

### Step 4: Run the test
```cmd
test_phase1_simple.exe
```

---

## Alternative: Use the batch file

Double-click `build_and_run_phase1.bat` in Windows Explorer

---

## Expected Output

```
=== Phase 1 Simple BFS Test ===

Loaded: datasets/dense_graph_20k.txt
Vertices: 20000
Edges: 249750
Avg Degree: 24.975

Running CPU BFS...
CPU Time: XX.XX ms

Warming up GPU baseline...
Running GPU Baseline BFS...
GPU Baseline Time: XX.XX ms
Baseline Speedup vs CPU: X.XXx

Warming up GPU Phase 1...
Running GPU Phase 1 BFS...
GPU Phase 1 Time: XX.XX ms
  - Kernel Time: XX.XX ms
  - MemCpy Time: XX.XX ms
  - BFS Levels: XX
Phase 1 Speedup vs CPU: X.XXx
Phase 1 Speedup vs Baseline: 1.2x    <-- Should be 1.15-1.30x
Phase 1 Improvement: 20.0%           <-- Should be 15-30%

Correctness:
  Baseline: PASS
  Phase 1:  PASS

SUCCESS! Phase 1 is faster and correct!
```

---

## Troubleshooting

### Error: "Cannot find compiler 'cl.exe'"
**Solution:** Use "x64 Native Tools Command Prompt for VS 2022" instead of regular Command Prompt

### Error: Graph file not found
**Solution:** Make sure you're in the correct directory with `datasets/` folder

### Error: Out of memory
**Solution:** Try with smaller graph: `dense_graph_5k.txt` or `dense_graph_10k.txt`

---

## Full Benchmark (All 3 Algorithms)

If simple test works, compile the full benchmark:

```cmd
nvcc -o benchmark_phase1.exe src/benchmark_phase1.cpp src/gpu/baseline/*.cu src/gpu/phase1/*.cu src/cpu/*.cpp src/core/graph.cpp -I. -std=c++17 -Xcompiler "/openmp /EHsc" --generate-code arch=compute_86,code=sm_86
```

Then run:
```cmd
benchmark_phase1.exe
```

This will test BFS, SSSP, and Connected Components on all 4 graph sizes and export results to CSV.

---

##Note on Compute Capability

Your RTX 4060 is compute capability 8.6 (Ada Lovelace architecture).

If you get compute capability errors, try:
- `--generate-code arch=compute_86,code=sm_86` (for RTX 4060)
- Or use `--gpu-architecture=compute_86`

---

## Quick Commands Reference

**Compile simple test:**
```cmd
nvcc -o test_phase1_simple.exe test_phase1_simple.cpp src/gpu/baseline/bfs_gpu_baseline.cu src/gpu/phase1/bfs_gpu_phase1.cu src/cpu/bfs_cpu.cpp src/core/graph.cpp -I. -std=c++17 -Xcompiler "/openmp /EHsc"
```

**Run:**
```cmd
test_phase1_simple.exe
```

**Clean:**
```cmd
del *.exe *.obj *.exp *.lib
```
