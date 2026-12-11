import os
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

from gpu_kernels.triton_gemm import generate_gemm_search_space
from gpu_kernels.triton_mem_ops import generate_mem_op_search_space
from engine.benchmarker import KernelBenchmarker
from profiler.workload_analyzer import measure_op_baseline

def main():
    bench = KernelBenchmarker()

    gemm_space = generate_gemm_search_space()
    sm_space = generate_mem_op_search_space(128)
    ln_space = generate_mem_op_search_space(768)

    print("=" * 72)
    print("PGC CUDA Autotuner — Phase 3 Kernel & Benchmarker Verification")
    print("=" * 72)
    print(f"Pruned GEMM Search Space Size      : {len(gemm_space)} configurations")
    print(f"Pruned Softmax Search Space Size   : {len(sm_space)} configurations")
    print(f"Pruned LayerNorm Search Space Size : {len(ln_space)} configurations\n")

    # 1. Test GEMM on BERT shape (1024, 768, 768)
    base_gemm_ms, base_gemm_tf = measure_op_baseline("GEMM", 1024, 768, 768)
    valid, lat, tf, comp_ms = bench.evaluate_candidate("GEMM", 1024, 768, 768, gemm_space[10])
    print(f"[GEMM 1024x768x768] PyTorch: {base_gemm_ms:.4f} ms ({base_gemm_tf:.2f} TFLOPS) | "
          f"Triton Sample: valid={valid}, {lat:.4f} ms ({tf:.2f} TFLOPS), compile={comp_ms:.1f} ms")

    # 2. Test Softmax on BERT Attention shape (12288, 128)
    base_sm_ms, base_sm_bw = measure_op_baseline("Softmax", 12288, 128, 1)
    valid_sm, lat_sm, bw_sm, comp_sm = bench.evaluate_candidate("Softmax", 12288, 128, 1, sm_space[2])
    print(f"[Softmax 12288x128] PyTorch: {base_sm_ms:.4f} ms ({base_sm_bw:.2f} GB/s)  | "
          f"Triton Sample: valid={valid_sm}, {lat_sm:.4f} ms ({bw_sm:.2f} GB/s), compile={comp_sm:.1f} ms")

    # 3. Test LayerNorm on BERT Hidden shape (1024, 768)
    base_ln_ms, base_ln_bw = measure_op_baseline("LayerNorm", 1024, 768, 1)
    valid_ln, lat_ln, bw_ln, comp_ln = bench.evaluate_candidate("LayerNorm", 1024, 768, 1, ln_space[2])
    print(f"[LayerNorm 1024x768] PyTorch: {base_ln_ms:.4f} ms ({base_ln_bw:.2f} GB/s)  | "
          f"Triton Sample: valid={valid_ln}, {lat_ln:.4f} ms ({bw_ln:.2f} GB/s), compile={comp_ln:.1f} ms")

    print("=" * 72)

if __name__ == "__main__":
    main()
