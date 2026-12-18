import math
import torch
import triton
import triton.language as tl
from typing import List, Dict, Any


def generate_flash_attn_search_space() -> List[Dict[str, Any]]:
    """Generate pruned search space for Fused Multi-Head Attention."""
    space = []
    for bm in [32, 64, 128]:
        for bn in [32, 64]:
            for warps in [4, 8]:
                for stages in [2, 3]:
                    space.append({
                        "BLOCK_M": bm,
                        "BLOCK_N": bn,
                        "num_warps": warps,
                        "num_stages": stages,
                    })
    return space


@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """SRAM-tiled online-softmax FlashAttention forward kernel (Q @ K^T -> Softmax -> V)."""
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    q_offset = off_z * stride_qz + off_h * stride_qh
    k_offset = off_z * stride_kz + off_h * stride_kh
    v_offset = off_z * stride_vz + off_h * stride_vh
    o_offset = off_z * stride_oz + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n
        k_ptrs = K + k_offset + curr_n[:, None] * stride_kn + offs_d[None, :] * stride_kk
        v_ptrs = V + v_offset + curr_n[:, None] * stride_vn + offs_d[None, :] * stride_vk

        k = tl.load(k_ptrs, mask=curr_n[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=curr_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k)) * sm_scale
        qk = tl.where(curr_n[None, :] < N_CTX, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)

        alpha = tl.exp(m_i - m_ij)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def triton_flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    """Launch Fused Multi-Head Attention kernel on (B, H, N_CTX, HEAD_DIM) FP16 tensors."""
    B, H, N_CTX, HEAD_DIM = q.shape
    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    grid = (triton.cdiv(N_CTX, cfg["BLOCK_M"]), B * H)
    _flash_attn_fwd_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        B, H, N_CTX, sm_scale,
        BLOCK_M=cfg["BLOCK_M"],
        BLOCK_N=cfg["BLOCK_N"],
        HEAD_DIM=HEAD_DIM,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out
