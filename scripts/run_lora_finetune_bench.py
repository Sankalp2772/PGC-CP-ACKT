import sqlite3
import time
import torch
import torch.nn as nn
from db.knowledge_base import KnowledgeBase
from engine.model_patcher import patch_model_with_tuned_kernels


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen (or tuned) Linear layer."""

    def __init__(self, base_layer: nn.Module, in_features: int, out_features: int, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Parameter(torch.randn(in_features, r, dtype=torch.float16, device="cuda") * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(r, out_features, dtype=torch.float16, device="cuda"))
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a @ self.lora_b) * self.scale


def inject_lora(model: nn.Module, r: int = 8):
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and mod.in_features >= 256 and mod.out_features >= 256:
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], LoRALinear(mod, mod.in_features, mod.out_features, r=r))


def benchmark_training_steps(model: nn.Module, x: torch.Tensor, target: torch.Tensor, steps: int = 20):
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    loss_fn = nn.MSELoss()

    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        optimizer.zero_grad()
        loss = loss_fn(model(x), target)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(model(x), target)
        loss.backward()
        optimizer.step()
    end.record()
    torch.cuda.synchronize()

    total_ms = start.elapsed_time(end)
    step_ms = total_ms / steps
    samples_per_sec = (x.shape[0] * 1000.0) / step_ms
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return step_ms, samples_per_sec, peak_mem_mb


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for LoRA fine-tuning benchmark.")

    batch_size, seq_len, hidden = 8, 128, 768
    x = torch.randn(batch_size, seq_len, hidden, dtype=torch.float16, device="cuda")
    target = torch.randn_like(x)

    # Lightweight 6-layer Transformer FFN stack representing BERT/ViT blocks
    def make_model():
        return nn.Sequential(*[
            nn.Sequential(
                nn.Linear(hidden, hidden * 4),
                nn.GELU(),
                nn.Linear(hidden * 4, hidden),
                nn.LayerNorm(hidden),
            )
            for _ in range(6)
        ]).cuda().half()

    base_model = make_model()
    inject_lora(base_model, r=8)
    base_ms, base_sps, base_mem = benchmark_training_steps(base_model, x, target)

    kb = KnowledgeBase("pgc_autotuner.db")
    tuned_model = make_model()
    patched = patch_model_with_tuned_kernels(tuned_model, x, kb, min_speedup=1.05, dtype=torch.float16)
    inject_lora(tuned_model, r=8)
    tuned_ms, tuned_sps, tuned_mem = benchmark_training_steps(tuned_model, x, target)

    print(f"Baseline LoRA: {base_ms:.3f} ms/step | {base_sps:.1f} samples/s | {base_mem:.1f} MB")
    print(f"Tuned LoRA ({patched} patched): {tuned_ms:.3f} ms/step | {tuned_sps:.1f} samples/s | {tuned_mem:.1f} MB")

    conn = sqlite3.connect("pgc_autotuner.db")
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS lora_benchmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                baseline_step_ms REAL,
                tuned_step_ms REAL,
                baseline_samples_sec REAL,
                tuned_samples_sec REAL,
                peak_mem_mb REAL,
                patched_layers INTEGER
            )
        """)
        conn.execute(
            "INSERT INTO lora_benchmarks (baseline_step_ms, tuned_step_ms, baseline_samples_sec, tuned_samples_sec, peak_mem_mb, patched_layers) VALUES (?, ?, ?, ?, ?, ?)",
            (base_ms, tuned_ms, base_sps, tuned_sps, tuned_mem, patched),
        )


if __name__ == "__main__":
    main()
