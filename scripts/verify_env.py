import sys
import platform
import torch

def check_environment():
    print("=" * 60)
    print("PGC CUDA Autotuner - Phase 1 Environment Verification")
    print("=" * 60)
    print(f"OS / Platform     : {platform.system()} {platform.release()}")
    print(f"Python Version    : {sys.version.split()[0]}")
    print(f"PyTorch Version   : {torch.__version__}")
    print(f"CUDA Available    : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available. Check NVIDIA drivers and PyTorch CUDA build.")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU Device        : {device_name}")
    print(f"Compute Capability: sm_{major}{minor} ({major}.{minor})")
    print(f"Total VRAM        : {total_vram_gb:.2f} GB")
    print(f"PyTorch CUDA Ver  : {torch.version.cuda}")

    try:
        import triton
        import triton.language as tl

        @triton.jit
        def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            y = tl.load(y_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + y, mask=mask)

        size = 1024
        x = torch.ones(size, device="cuda", dtype=torch.float16)
        y = torch.full((size,), 2.0, device="cuda", dtype=torch.float16)
        out = torch.empty_like(x)
        add_kernel[(1,)](x, y, out, size, BLOCK_SIZE=1024)
        torch.cuda.synchronize()
        assert torch.allclose(out, torch.full_like(x, 3.0)), "Triton output mismatch!"
        print(f"Triton Status     : OK (v{triton.__version__} - JIT kernel executed & verified)")
    except Exception as e:
        print(f"Triton Status     : FAILED ({e})")

    for pkg in ["optuna", "xgboost", "sklearn", "pandas", "streamlit", "transformers"]:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"Package {pkg:<10}: OK ({ver})")
        except ImportError:
            print(f"Package {pkg:<10}: MISSING")

    print("=" * 60)

if __name__ == "__main__":
    check_environment()
