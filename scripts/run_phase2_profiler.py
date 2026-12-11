import os
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

import torch
import torchvision.models as models
from transformers import BertConfig, BertModel
from db.knowledge_base import KnowledgeBase
from profiler.workload_analyzer import profile_model_workloads, measure_op_baseline

def main():
    kb = KnowledgeBase("pgc_autotuner.db")
    dtype = torch.float16

    print("=" * 75)
    print("PGC CUDA Autotuner — Phase 2 AI Workload Extraction & Baseline Profiling")
    print("=" * 75)

    # 1. ResNet-18 (Batch=16, 224x224)
    resnet = models.resnet18(weights=None)
    x_resnet = torch.randn((16, 3, 224, 224), device="cuda", dtype=dtype)
    e2e_res, ops_res = profile_model_workloads("ResNet-18", resnet, x_resnet, dtype=dtype)
    print(f"\n[Model: ResNet-18 | Batch=16] End-to-End Baseline Latency: {e2e_res:.3f} ms")
    for op in ops_res[:6]:
        kb.upsert_workload(
            op["model_name"], op["operator"], op["M"], op["N"], op["K"],
            op["dtype"], op["count"], op["baseline_ms"], op["baseline_tput"]
        )
        print(f"  {op['operator']:<10} shape=({op['M']:>5}, {op['N']:>4}, {op['K']:>4}) x{op['count']:<2} | "
              f"Base: {op['baseline_ms']:.4f} ms ({op['baseline_tput']:.2f} TFLOPS)")

    # 2. MobileNetV2 (Batch=16, 224x224)
    mobilenet = models.mobilenet_v2(weights=None)
    e2e_mob, ops_mob = profile_model_workloads("MobileNetV2", mobilenet, x_resnet, dtype=dtype)
    print(f"\n[Model: MobileNetV2 | Batch=16] End-to-End Baseline Latency: {e2e_mob:.3f} ms")
    for op in ops_mob[:6]:
        kb.upsert_workload(
            op["model_name"], op["operator"], op["M"], op["N"], op["K"],
            op["dtype"], op["count"], op["baseline_ms"], op["baseline_tput"]
        )
        print(f"  {op['operator']:<10} shape=({op['M']:>5}, {op['N']:>4}, {op['K']:>4}) x{op['count']:<2} | "
              f"Base: {op['baseline_ms']:.4f} ms ({op['baseline_tput']:.2f} TFLOPS)")

    # 3. BERT-base (Batch=8, SeqLen=128)
    bert_cfg = BertConfig(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072)
    bert = BertModel(bert_cfg)
    input_ids = torch.randint(0, 30522, (8, 128), device="cuda")
    e2e_bert, ops_bert = profile_model_workloads("BERT-base", bert, {"input_ids": input_ids}, dtype=dtype)

    # Also capture BERT Multi-Head Attention Softmax: (Batch * Heads * SeqLen, SeqLen) = (8*12*128, 128)
    sm_M, sm_N = 8 * 12 * 128, 128
    sm_ms, sm_gbps = measure_op_baseline("Softmax", sm_M, sm_N, 1, dtype=dtype)
    ops_bert.append({
        "model_name": "BERT-base", "operator": "Softmax",
        "M": sm_M, "N": sm_N, "K": 1, "dtype": "float16",
        "count": 12, "baseline_ms": sm_ms, "baseline_tput": sm_gbps,
        "total_time_contribution_ms": sm_ms * 12
    })

    print(f"\n[Model: BERT-base | Batch=8, Seq=128] End-to-End Baseline Latency: {e2e_bert:.3f} ms")
    for op in ops_bert:
        kb.upsert_workload(
            op["model_name"], op["operator"], op["M"], op["N"], op["K"],
            op["dtype"], op["count"], op["baseline_ms"], op["baseline_tput"]
        )
        unit = "TFLOPS" if op["operator"] == "GEMM" else "GB/s"
        print(f"  {op['operator']:<10} shape=({op['M']:>5}, {op['N']:>4}, {op['K']:>4}) x{op['count']:<2} | "
              f"Base: {op['baseline_ms']:.4f} ms ({op['baseline_tput']:.2f} {unit})")

    print("\n" + "=" * 75)
    print("Saved all extracted workloads & baselines to pgc_autotuner.db")

if __name__ == "__main__":
    main()
