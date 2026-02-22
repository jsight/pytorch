"""Benchmark FP16 vs FP32 matmul on CPU.

Measures the performance gap between FP16 and FP32 matrix multiplication
on the current CPU. On Intel CPUs without native FP16 BLAS support (e.g.,
consumer i7/i9 without AVX_NE_CONVERT or AVX512_FP16), FP16 historically
fell through to a naive scalar loop. With the sgemm_ fallback optimization,
FP16 should approach FP32 performance (plus a small conversion overhead).

Usage:
    python benchmarks/fp16_gemm_benchmark.py
"""

import time
import torch


def benchmark_mm(m, n, k, dtype, n_warmup=5, n_iter=50):
    a = torch.randn(m, k, dtype=dtype)
    b = torch.randn(k, n, dtype=dtype)

    for _ in range(n_warmup):
        torch.mm(a, b)

    start = time.perf_counter()
    for _ in range(n_iter):
        torch.mm(a, b)
    elapsed = time.perf_counter() - start

    avg_ms = elapsed / n_iter * 1000
    gflops = 2 * m * n * k / (elapsed / n_iter) / 1e9
    return avg_ms, gflops


def main():
    sizes = [
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        # Rectangular cases common in neural networks
        (1, 1024, 1024),   # GEMV-like
        (128, 4096, 1024),  # Linear layer
        (128, 1024, 4096),  # Linear layer
    ]

    print(f"{'Size':>25s}  {'FP32 ms':>10s}  {'FP32 GFLOP/s':>14s}  "
          f"{'FP16 ms':>10s}  {'FP16 GFLOP/s':>14s}  {'Ratio':>8s}")
    print("-" * 95)

    for m, n, k in sizes:
        fp32_ms, fp32_gf = benchmark_mm(m, n, k, torch.float32)
        fp16_ms, fp16_gf = benchmark_mm(m, n, k, torch.float16)
        ratio = fp16_ms / fp32_ms if fp32_ms > 0 else float("inf")
        label = f"{m}x{k} @ {k}x{n}"
        print(f"{label:>25s}  {fp32_ms:10.3f}  {fp32_gf:14.1f}  "
              f"{fp16_ms:10.3f}  {fp16_gf:14.1f}  {ratio:8.2f}x")

    # Also benchmark transposed cases
    print()
    print("Transposed cases (1024x1024x1024):")
    m = n = k = 1024
    for desc, make_a, make_b in [
        ("A.T @ B", lambda: torch.randn(k, m, dtype=torch.float16).t(),
                    lambda: torch.randn(k, n, dtype=torch.float16)),
        ("A @ B.T", lambda: torch.randn(m, k, dtype=torch.float16),
                    lambda: torch.randn(n, k, dtype=torch.float16).t()),
        ("A.T @ B.T", lambda: torch.randn(k, m, dtype=torch.float16).t(),
                      lambda: torch.randn(n, k, dtype=torch.float16).t()),
    ]:
        a = make_a()
        b = make_b()
        for _ in range(5):
            torch.mm(a, b)
        start = time.perf_counter()
        for _ in range(50):
            torch.mm(a, b)
        elapsed = time.perf_counter() - start
        avg_ms = elapsed / 50 * 1000
        gflops = 2 * m * n * k / (elapsed / 50) / 1e9
        print(f"  {desc:>12s}  {avg_ms:10.3f} ms  {gflops:10.1f} GFLOP/s")


if __name__ == "__main__":
    main()
