@echo off
echo ====================================
echo Phase 1 Build and Test Script
echo ====================================
echo.

REM Setup Visual Studio environment
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
    call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)
if errorlevel 1 (
    call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)

echo Visual Studio environment configured
echo.

echo Compiling Phase 1 simple test...
nvcc -o test_phase1_simple.exe test_phase1_simple.cpp ^
  src/gpu/baseline/bfs_gpu_baseline.cu ^
  src/gpu/phase1/bfs_gpu_phase1.cu ^
  src/cpu/bfs_cpu.cpp ^
  src/core/graph.cpp ^
  -I. -std=c++17 ^
  -Xcompiler "/openmp /EHsc" ^
  --generate-code arch=compute_86,code=sm_86

if errorlevel 1 (
    echo.
    echo ========================================
    echo ERROR: Compilation failed!
    echo ========================================
    pause
    exit /b 1
)

echo.
echo ========================================
echo Compilation successful!
echo ========================================
echo.
echo Running benchmark...
echo.

test_phase1_simple.exe

echo.
echo ========================================
echo Test complete!
echo ========================================
pause
