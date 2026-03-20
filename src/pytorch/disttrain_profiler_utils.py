"""PyTorch profiling utilities for DistTrain."""

import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.cuda


@dataclass
class DistTrainGPUMemoryStats:
    """GPU memory statistics snapshot."""

    allocated_gb: float
    reserved_gb: float
    max_allocated_gb: float
    max_reserved_gb: float

    @staticmethod
    def capture(device: int = 0) -> "DistTrainGPUMemoryStats":
        """Capture current GPU memory stats."""
        if not torch.cuda.is_available():
            return DistTrainGPUMemoryStats(0.0, 0.0, 0.0, 0.0)
        return DistTrainGPUMemoryStats(
            allocated_gb=torch.cuda.memory_allocated(device) / (1024**3),
            reserved_gb=torch.cuda.memory_reserved(device) / (1024**3),
            max_allocated_gb=torch.cuda.max_memory_allocated(device) / (1024**3),
            max_reserved_gb=torch.cuda.max_memory_reserved(device) / (1024**3),
        )


@dataclass
class DistTrainStepProfile:
    """Timing profile for a single training step."""

    forward_ms: float = 0.0
    backward_ms: float = 0.0
    optimizer_ms: float = 0.0
    communication_ms: float = 0.0
    total_ms: float = 0.0


def create_disttrain_pytorch_profiler(
    log_dir: str = "./logs/fsdp",
    wait_steps: int = 2,
    warmup_steps: int = 2,
    active_steps: int = 6,
    repeat: int = 1,
) -> torch.profiler.profile:
    """Create a PyTorch profiler with TensorBoard export."""
    os.makedirs(log_dir, exist_ok=True)

    return torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(
            wait=wait_steps,
            warmup=warmup_steps,
            active=active_steps,
            repeat=repeat,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(log_dir),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
    )


@contextmanager
def disttrain_cuda_timer(device: int = 0):
    """Context manager to time CUDA operations accurately."""
    if not torch.cuda.is_available():
        yield lambda: 0.0
        return

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize(device)
    start.record()

    def get_elapsed_ms():
        end.record()
        torch.cuda.synchronize(device)
        return start.elapsed_time(end)

    yield get_elapsed_ms


def disttrain_log_memory_breakdown(step: int, rank: int = 0) -> dict:
    """Log detailed GPU memory breakdown for analysis."""
    if not torch.cuda.is_available():
        return {}

    stats = torch.cuda.memory_stats(rank)
    breakdown = {
        "step": step,
        "rank": rank,
        "active_bytes_gb": stats.get("active_bytes.all.current", 0) / (1024**3),
        "allocated_bytes_gb": stats.get("allocated_bytes.all.current", 0) / (1024**3),
        "reserved_bytes_gb": stats.get("reserved_bytes.all.current", 0) / (1024**3),
        "num_alloc_retries": stats.get("num_alloc_retries", 0),
        "num_ooms": stats.get("num_ooms", 0),
    }
    return breakdown
