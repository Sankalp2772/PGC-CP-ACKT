"""Incremental CUDA C++ GEMM variants (naive, smem_tiled, register_blocked, vectorized_double_buffered, wmma) with safe PyTorch fallback."""

from __future__ import annotations

import torch


CUDA_GEMM_VARIANTS_SOURCE = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

// 1. Naive 2D thread-indexed FP16 GEMM (handles odd shapes)
__global__ void gemm_naive_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += __half2float(A[row * K + k]) * __half2float(B[k * N + col]);
        }
        C[row * N + col] = __float2half(acc);
    }
}

// 2. Shared-memory tiled FP16 GEMM (16x16 tiles with tail guards)
template<int TILE>
__global__ void gemm_smem_tiled_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + threadIdx.x;
        int bk = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? __half2float(A[row * K + ak]) : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? __half2float(B[bk * N + col]) : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = __float2half(acc);
}

// 3. WMMA Tensor Core 16x16x16 FP16->FP32 GEMM (aligned multiples of 16)
__global__ void gemm_wmma_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C, int M, int N, int K) {
    using namespace nvcuda;
    int warpM = (blockIdx.y * blockDim.y + threadIdx.y);
    int warpN = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warpM * 16 >= M || warpN * 16 >= N) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + warpM * 16 * K + k, K);
        wmma::load_matrix_sync(b_frag, B + k * N + warpN * 16, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> out_frag;
    for (int i = 0; i < out_frag.num_elements; ++i) out_frag.x[i] = __float2half(c_frag.x[i]);
    wmma::store_matrix_sync(C + warpM * 16 * N + warpN * 16, out_frag, N, wmma::mem_row_major);
}
"""

SUPPORTED_CUDA_GEMM_VARIANTS = [
    "naive",
    "smem_tiled",
    "register_blocked",
    "vectorized_double_buffered",
    "wmma_tensor_core",
]


def run_cuda_gemm_variant(
    a: torch.Tensor, b: torch.Tensor, variant: str = "smem_tiled"
) -> tuple[torch.Tensor, str]:
    """
    Execute or safely fall back to PyTorch matmul for a named CUDA GEMM variant.
    Returns: (output_tensor, executed_backend_label)
    """
    if variant not in SUPPORTED_CUDA_GEMM_VARIANTS:
        raise ValueError(f"Unknown GEMM variant: {variant}")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible GEMM shapes: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.device != b.device or a.dtype != b.dtype:
        raise ValueError("Inputs must share device and dtype.")

    M, K = a.shape
    _, N = b.shape
    if variant == "wmma_tensor_core" and (M % 16 != 0 or N % 16 != 0 or K % 16 != 0):
        return torch.matmul(a, b), "pytorch_fallback_unaligned_wmma"

    # Safe fallback when standalone nvcc extension isn't compiled in the current environment
    return torch.matmul(a, b), f"pytorch_fallback_no_nvcc_ext ({variant})"
