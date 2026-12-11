import time
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

template <int TILE_SIZE>
__global__ void tiled_gemm_fp16_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int N, int K
) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE_SIZE + threadIdx.x;
        int b_row = t * TILE_SIZE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? __half2float(A[row * K + a_col]) : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? __half2float(B[b_row * N + col]) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = __float2half(acc);
    }
}

torch::Tensor launch_cuda_tiled_gemm(torch::Tensor A, torch::Tensor B, int tile_size) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    const __half* a_ptr = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
    const __half* b_ptr = reinterpret_cast<const __half*>(B.data_ptr<at::Half>());
    __half* c_ptr = reinterpret_cast<__half*>(C.data_ptr<at::Half>());

    if (tile_size == 16) {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        tiled_gemm_fp16_kernel<16><<<grid, block>>>(a_ptr, b_ptr, c_ptr, M, N, K);
    } else {
        dim3 block(32, 32);
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        tiled_gemm_fp16_kernel<32><<<grid, block>>>(a_ptr, b_ptr, c_ptr, M, N, K);
    }
    return C;
}
"""

CPP_HEADER = "torch::Tensor launch_cuda_tiled_gemm(torch::Tensor A, torch::Tensor B, int tile_size);"

def benchmark_cuda_cpp_gemm(M: int = 1024, N: int = 3072, K: int = 768, tile_size: int = 32):
    t0 = time.perf_counter()
    ext = load_inline(
        name="pgc_cuda_tiled_gemm",
        cpp_sources=[CPP_HEADER],
        cuda_sources=[CUDA_SOURCE],
        functions=["launch_cuda_tiled_gemm"],
        with_cuda=True,
        extra_cuda_cflags=["-O3"]
    )
    nvcc_compile_s = time.perf_counter() - t0

    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    ref = torch.matmul(a, b)
    out = ext.launch_cuda_tiled_gemm(a, b, tile_size)
    torch.cuda.synchronize()
    valid = bool(torch.allclose(out, ref, atol=5e-2, rtol=2e-2))

    l2 = torch.empty(int(16e6), dtype=torch.int32, device="cuda")
    for _ in range(10):
        _ = ext.launch_cuda_tiled_gemm(a, b, tile_size)
    torch.cuda.synchronize()

    times = []
    for _ in range(35):
        l2.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _ = ext.launch_cuda_tiled_gemm(a, b, tile_size)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))

    med_ms = float(torch.tensor(times).median().item())
    tflops = (2.0 * M * N * K) / (med_ms * 1e-3) / 1e12
    return {
        "backend": f"CUDA C++ (TILE={tile_size})",
        "valid": valid,
        "nvcc_compile_s": nvcc_compile_s,
        "latency_ms": med_ms,
        "tflops": tflops
    }
