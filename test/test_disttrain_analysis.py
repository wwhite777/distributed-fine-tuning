"""Tests for DistTrain analysis modules."""

import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.analysis.disttrain_memory_profiler import estimate_disttrain_memory_breakdown
from src.analysis.disttrain_scaling_analysis import (
    compute_strong_scaling_efficiency,
    compute_weak_scaling_efficiency,
)
from src.analysis.disttrain_framework_compare import generate_comparison_table


class TestDistTrainMemoryBreakdown:
    """Tests for memory estimation."""

    def test_fsdp_reduces_memory(self):
        single = estimate_disttrain_memory_breakdown(8.0, num_gpus=1, sharding="fsdp")
        multi = estimate_disttrain_memory_breakdown(8.0, num_gpus=4, sharding="fsdp")
        # Params/grads/optimizer should be ~4x smaller with 4 GPUs
        assert multi["Parameters"] < single["Parameters"]
        assert multi["Optimizer States"] < single["Optimizer States"]

    def test_ddp_no_param_sharding(self):
        single = estimate_disttrain_memory_breakdown(8.0, num_gpus=1, sharding="ddp")
        multi = estimate_disttrain_memory_breakdown(8.0, num_gpus=4, sharding="ddp")
        # DDP doesn't shard parameters
        assert single["Parameters"] == multi["Parameters"]

    def test_activation_checkpointing_saves_memory(self):
        with_ckpt = estimate_disttrain_memory_breakdown(8.0, activation_checkpointing=True)
        without_ckpt = estimate_disttrain_memory_breakdown(8.0, activation_checkpointing=False)
        assert with_ckpt["Activations"] < without_ckpt["Activations"]

    def test_total_is_sum(self):
        breakdown = estimate_disttrain_memory_breakdown(8.0)
        components_sum = sum(v for k, v in breakdown.items() if k != "Total")
        assert abs(breakdown["Total"] - components_sum) < 0.001


class TestDistTrainScalingEfficiency:
    """Tests for scaling efficiency computation."""

    def test_perfect_strong_scaling(self):
        throughputs = {1: 1000, 2: 2000, 4: 4000}
        efficiency = compute_strong_scaling_efficiency(throughputs)
        assert efficiency[1] == 100.0
        assert efficiency[2] == 100.0
        assert efficiency[4] == 100.0

    def test_sublinear_strong_scaling(self):
        throughputs = {1: 1000, 2: 1800, 4: 3200}
        efficiency = compute_strong_scaling_efficiency(throughputs)
        assert efficiency[1] == 100.0
        assert efficiency[2] == 90.0
        assert efficiency[4] == 80.0

    def test_weak_scaling(self):
        per_gpu = {1: 1000, 2: 950, 4: 900}
        efficiency = compute_weak_scaling_efficiency(per_gpu)
        assert efficiency[1] == 100.0
        assert efficiency[2] == 95.0
        assert efficiency[4] == 90.0


class TestDistTrainComparisonTable:
    """Tests for comparison table generation."""

    def test_generates_markdown_table(self):
        data = {
            "fsdp2": [{"summary": {
                "final_loss": 2.1,
                "peak_memory_gb": 35.0,
                "perf/throughput_tokens_per_sec": 4500,
            }}],
        }
        table = generate_comparison_table(data)
        assert "| Framework" in table
        assert "fsdp2" in table
        assert "2.1" in table
