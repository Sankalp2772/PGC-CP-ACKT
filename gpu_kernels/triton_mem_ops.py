import torch
import triton
import triton.language as tl
from typing import Dict, List, Any

@triton.jit
def fused_softmax_kernel(
    output_ptr, input_ptr, input_row_stride, output_row_stride, n_cols,
    BLOCK_SIZE: tl.constexpr
):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    mask = col_offsets < n_cols

    row = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = (numerator / denominator).to(output_ptr.dtype.element_ty)

    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)

def launch_triton_softmax(x: torch.Tensor, config: Dict[str, Any]) -> torch.Tensor:
    n_rows, n_cols = x.shape
    BLOCK_SIZE = max(triton.next_power_of_2(n_cols), config.get("MIN_BLOCK", 128))
    y = torch.empty_like(x)
    fused_softmax_kernel[(n_rows,)](
        y, x, x.stride(0), y.stride(0), n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )
    return y

@triton.jit
def fused_layernorm_kernel(
    X, Y, W, B, stride, N, eps,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    Y += row * stride
    X += row * stride

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x_centered * rstd) * w + b
    tl.store(Y + cols, y.to(Y.dtype.element_ty), mask=mask)

def launch_triton_layernorm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, config: Dict[str, Any], eps: float = 1e-5
) -> torch.Tensor:
    n_rows, n_cols = x.shape
    BLOCK_SIZE = max(triton.next_power_of_2(n_cols), config.get("MIN_BLOCK", 128))
    y = torch.empty_like(x)
    fused_layernorm_kernel[(n_rows,)](
        x, y, weight, bias, x.stride(0), n_cols, eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )
    return y

def generate_mem_op_search_space(n_cols: int) -> List[Dict[str, Any]]:
    base_block = triton.next_power_of_2(n_cols)
    configs = []
    for mult in [1, 2, 4]:
        block = base_block * mult
        if block > 8192:
            continue
        for warps in [1, 2, 4, 8, 16]:
            for stages in [1, 2, 3, 4]:
                configs.append({
                    "MIN_BLOCK": block,
                    "num_warps": warps,
                    "num_stages": stages,
                })
    return configs
