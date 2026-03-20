"""Tests for DistTrain profiler utilities."""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.pytorch.disttrain_profiler_utils import (
    DistTrainGPUMemoryStats,
    DistTrainStepProfile,
)


class TestDistTrainGPUMemoryStats:
    """Tests for GPU memory stats."""

    def test_capture_no_cuda(self):
        """Should return zeros when CUDA is not available."""
        stats = DistTrainGPUMemoryStats.capture(0)
        assert isinstance(stats.allocated_gb, float)
        assert isinstance(stats.reserved_gb, float)
        assert isinstance(stats.max_allocated_gb, float)
        assert isinstance(stats.max_reserved_gb, float)

    def test_dataclass_fields(self):
        stats = DistTrainGPUMemoryStats(
            allocated_gb=1.0,
            reserved_gb=2.0,
            max_allocated_gb=3.0,
            max_reserved_gb=4.0,
        )
        assert stats.allocated_gb == 1.0
        assert stats.max_reserved_gb == 4.0


class TestDistTrainStepProfile:
    """Tests for step profiling."""

    def test_defaults(self):
        profile = DistTrainStepProfile()
        assert profile.forward_ms == 0.0
        assert profile.total_ms == 0.0

    def test_custom_values(self):
        profile = DistTrainStepProfile(
            forward_ms=10.0,
            backward_ms=20.0,
            optimizer_ms=5.0,
            total_ms=35.0,
        )
        assert profile.forward_ms == 10.0
        assert profile.backward_ms == 20.0
