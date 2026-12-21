"""Matched CUDA Graph timing for FP16 GEMM search and confirmation."""

from datetime import datetime, timezone
import math
import platform
from random import Random
from statistics import median
from threading import Lock
from time import perf_counter

import torch
import triton
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from gpu_kernels.triton_gemm import generate_gemm_search_space, launch_triton_gemm


WORKLOADS = {
    "BERT FFN expansion": (1024, 3072, 768),
    "BERT projection": (512, 768, 768),
    "BERT FFN contraction": (512, 768, 3072),
    "MobileNet-style tall skinny": (50176, 144, 24),
    "Convolution-style GEMM": (3136, 64, 576),
    "Unaligned correctness case": (127, 259, 65),
}
FIXED_CONFIG = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=4, num_warps=4, num_stages=3)
NODES_PER_REPLAY = 32
ATOL, RTOL = 0.05, 0.02
GPU_LOCK = Lock()  # CUDA graph capture is process-wide.


def candidate_space(device: torch.device) -> list[dict]:
    from engine.predictor import prune_by_hardware_limits

    props = torch.cuda.get_device_properties(device)
    limit = getattr(props, "shared_memory_per_block_optin", 96 * 1024)
    return prune_by_hardware_limits(generate_gemm_search_space(), max_smem_bytes=limit)


def metadata(device: torch.device, seed: int, samples: int) -> dict:
    props = torch.cuda.get_device_properties(device)
    return {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "dtype": "float16",
        "seed": seed,
        "atol": ATOL,
        "rtol": RTOL,
        "samples_per_pass": samples,
        "nodes_per_replay": NODES_PER_REPLAY,
        "timing": "warm CUDA graph, event ms per GEMM",
    }


class GemmExperiment:
    def __init__(self, shape: tuple[int, int, int], device: torch.device, seed: int, samples: int):
        if len(shape) != 3 or min(shape) < 1 or samples < 3:
            raise ValueError("Supply three positive dimensions and at least three timing samples.")
        self.shape = shape
        self.device = device
        self.samples = samples
        m, n, k = shape
        # Inputs (FP16), output (FP16), reference and validation intermediates.
        if 10 * (m * k + k * n) + 32 * m * n > min(
            torch.cuda.mem_get_info(device)[0] // 2, 512 * 1024**2
        ):
            raise ValueError("This shape exceeds the experiment's GPU memory budget.")
        rng = torch.Generator(device=device).manual_seed(seed)
        self.a = torch.randn((m, k), generator=rng, device=device, dtype=torch.float16)
        self.b = torch.randn((k, n), generator=rng, device=device, dtype=torch.float16)
        self.out = torch.empty((m, n), device=device, dtype=torch.float16)
        self.reference = (self.a.double() @ self.b.double()).float()
        self.graphs = {}
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

    def prepare(self, key, config=None) -> dict:
        if config is None:
            def launch():
                torch.mm(self.a, self.b, out=self.out)
        else:
            def launch():
                launch_triton_gemm(self.a, self.b, config, out=self.out)

        started = perf_counter()
        self.out.fill_(float("nan"))
        try:
            launch()
        except (CompilationError, OutOfResources) as exc:
            return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
        actual = self.out.float()
        max_error = (actual - self.reference).abs().max().item()
        if not math.isfinite(max_error) or not torch.allclose(actual, self.reference, atol=ATOL, rtol=RTOL):
            return {"valid": False, "error": "FP64 reference mismatch",
                    "max_abs_error": max_error if math.isfinite(max_error) else None}

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(NODES_PER_REPLAY):
                launch()
        self.graphs[key] = graph
        return {"valid": True, "max_abs_error": max_error,
                "prepare_ms": (perf_counter() - started) * 1000}

    def measure(self, key) -> dict:
        graph = self.graphs[key]
        graph.replay()
        values = []
        for _ in range(self.samples):
            self.start.record()
            graph.replay()
            self.end.record()
            self.end.synchronize()
            values.append(self.start.elapsed_time(self.end) / NODES_PER_REPLAY)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise RuntimeError("Invalid CUDA event duration.")
        return {"median_ms": median(values), "samples_ms": values}


@torch.no_grad()
def measure_panel(shape, candidates, seed=42, samples=9, *, confirm_all=False, progress=None):
    """Measure one shared search pass, then independently remeasure selected configurations."""
    with GPU_LOCK:
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA-enabled PyTorch build and an NVIDIA GPU are required.")
        device = torch.device("cuda", torch.cuda.current_device())
        info = metadata(device, seed, samples)
        experiment = GemmExperiment(shape, device, seed, samples)
        started = perf_counter()
        baseline = experiment.prepare("pytorch")
        if not baseline["valid"]:
            raise RuntimeError(f"PyTorch baseline failed validation: {baseline['error']}")
        baseline["search"] = experiment.measure("pytorch")

        trials = []
        for index, config in enumerate(candidates, 1):
            trial = {"trial": index, "config": config, **experiment.prepare(index, config)}
            if trial["valid"]:
                trial["search"] = experiment.measure(index)
            trials.append(trial)
            if progress is not None:
                progress(index, len(candidates))
        search_seconds = perf_counter() - started
        valid = [trial for trial in trials if trial["valid"]]
        winner = min(valid, key=lambda trial: trial["search"]["median_ms"], default=None)
        targets = valid if confirm_all else ([winner] if winner else [])
        order = ["pytorch", *(trial["trial"] for trial in targets)]
        Random(seed ^ 0xC0DA).shuffle(order)
        confirmed = {key: experiment.measure(key) for key in order}
        baseline["confirmation"] = confirmed["pytorch"]
        for trial in targets:
            trial["confirmation"] = confirmed[trial["trial"]]
        return {
            "metadata": info, "shape": list(shape), "baseline": baseline, "trials": trials,
            "winner_trial": winner["trial"] if winner else None, "search_seconds": search_seconds,
        }


def live_search(shape, budget, strategy, progress=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this host.")
    space = candidate_space(torch.device("cuda", torch.cuda.current_device()))
    if not 1 <= budget <= min(25, len(space)):
        raise ValueError("Live trial budget is out of range.")
    if strategy == "Random":
        candidates = Random(42).sample(space, budget)
    elif strategy == "Grid":
        candidates = [space[i * len(space) // budget] for i in range(budget)]
    else:
        raise ValueError("Unknown search strategy.")
    return {**measure_panel(shape, candidates, progress=progress), "strategy": strategy}
