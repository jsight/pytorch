# FP16 GEMM Performance Fix for Intel CPUs Without Native FP16 Support

## Root Cause Analysis

**Why FP16 is catastrophically slow on Intel i7 CPUs:**

The dispatch chain for `torch.mm(fp16_tensor, fp16_tensor)` on a typical Intel i7:

1. **mkldnn_fp16_gemm** - Requires `AVX_NE_CONVERT` or `AVX512_FP16` ISA extensions. Consumer i7 CPUs don't have these. **Returns false.**
2. **BLAS_HAS_SHGEMM** (`shgemm_`) - Not defined on most BLAS builds. **Skipped.**
3. **gemm_stub** fallback - Routes to `gemm_core_<Half, float, Half>()` which calls `gemm_notrans_()` at `BlasKernel.cpp:139-168` - a **naive, unvectorized, unparallelized scalar triple nested loop** that converts each element individually.

Meanwhile, FP32 goes directly to MKL/OpenBLAS `sgemm_` which is highly optimized with SIMD, cache blocking, and multithreading. The performance gap is easily **100-1000x** for typical matrix sizes.

## Key Source Files (Before This Change)

- `aten/src/ATen/native/CPUBlas.cpp:397-456` — FP16 GEMM dispatch: tries mkldnn, then shgemm, then falls through to the naive `gemm_stub`
- `aten/src/ATen/native/cpu/BlasKernel.cpp:139-168` — The naive scalar triple-nested-loop fallback (`gemm_notrans_` for `scalar_t != opmath_t`)
- `aten/src/ATen/native/CPUBlas.cpp:224-242` — FP32 GEMM dispatch: calls `sgemm_` (MKL/OpenBLAS), the highly optimized path
- `aten/src/ATen/native/mkldnn/Utils.h:128-134` — `mkldnn_fp16_device_check()` requires `ideep::has_fp16_type_support()` which needs AVX_NE_CONVERT or AVX512_FP16

## Changes Made

### 1. `aten/src/ATen/native/CPUBlas.cpp` (+72 lines)

Two new fallback paths inserted in the FP16 GEMM dispatch chain:

- **Half→Half GEMM** (line ~453): When `BLAS_HAS_SHGEMM` is unavailable and mkldnn failed, converts FP16 inputs A and B to temporary FP32 buffers, calls the optimized `sgemm_`, then converts the FP32 result C back to FP16. Conversion cost is O(m\*k + k\*n + m\*n) which is dominated by the O(m\*n\*k) GEMM.

- **Half→Float GEMM** (line ~576): Same pattern but simpler since the output C is already float — only A and B need conversion.

Both follow the existing precedent set by the `BLAS_HAS_SHGEMM` path (line 425-451) which already does a similar convert+compute+convert pattern for the C matrix.

### 2. `test/test_linalg.py` (+36 lines)

New `test_fp16_mm_cpu_sgemm_fallback` test that verifies FP16 matmul correctness against FP32 reference across various matrix sizes (1x1 through 512x512), all transpose combinations, and addmm with non-trivial alpha/beta.

### 3. `benchmarks/fp16_gemm_benchmark.py` (new file)

Benchmark script to measure FP16 vs FP32 matmul performance across sizes from 64x64 to 2048x2048, including rectangular shapes common in neural networks and transposed variants.

## How to Verify on a Target PC

### Prerequisites

- An Intel CPU **without** AVX_NE_CONVERT or AVX512_FP16 (any consumer i7/i9 before Sapphire Rapids; check with `lscpu | grep -i avx`)
- A working PyTorch build environment (Python, C++ compiler, BLAS library like OpenBLAS or MKL)

### Build

Ask for the appropriate environment variables, then:

```bash
pip install -e . -v --no-build-isolation
```

### Run the benchmark (before/after comparison)

```bash
# First, run on an UNPATCHED build to see the slow FP16 baseline:
python benchmarks/fp16_gemm_benchmark.py

# Then checkout this branch, rebuild, and run again to see the improvement:
python benchmarks/fp16_gemm_benchmark.py
```

Expected results on a patched build: FP16 should be within ~1.5-2x of FP32 (the overhead is the FP16↔FP32 conversion). On an unpatched build, FP16 can be 100-1000x slower than FP32 for large matrices.

### Run the correctness test

```bash
python test/test_linalg.py -k test_fp16_mm_cpu_sgemm_fallback
```

### Quick smoke test (interactive)

```python
import torch, time

a = torch.randn(1024, 1024, dtype=torch.float16)
b = torch.randn(1024, 1024, dtype=torch.float16)

# Warmup
for _ in range(3): torch.mm(a, b)

start = time.perf_counter()
for _ in range(50): torch.mm(a, b)
print(f"FP16: {(time.perf_counter() - start)/50*1000:.1f} ms")

a32, b32 = a.float(), b.float()
for _ in range(3): torch.mm(a32, b32)

start = time.perf_counter()
for _ in range(50): torch.mm(a32, b32)
print(f"FP32: {(time.perf_counter() - start)/50*1000:.1f} ms")
```

On a patched build, FP16 and FP32 times should be in the same ballpark. On an unpatched build, FP16 will be orders of magnitude slower.
