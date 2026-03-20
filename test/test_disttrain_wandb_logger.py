"""Tests for DistTrain W&B logger."""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.mlops.disttrain_wandb_logger import (
    DistTrainMetrics,
    DistTrainWandbLogger,
    create_disttrain_logger,
)


class TestDistTrainMetrics:
    """Tests for metrics container."""

    def test_defaults(self):
        m = DistTrainMetrics()
        assert m.step == 0
        assert m.loss == 0.0
        assert m.extra == {}

    def test_custom_values(self):
        m = DistTrainMetrics(
            step=100,
            loss=2.5,
            throughput_tokens_per_sec=4500.0,
            extra={"custom_key": 1.0},
        )
        assert m.step == 100
        assert m.loss == 2.5
        assert m.extra["custom_key"] == 1.0


class TestDistTrainWandbLogger:
    """Tests for W&B logger (offline, no actual W&B calls)."""

    def test_init_without_wandb(self):
        logger = DistTrainWandbLogger(project="test")
        assert logger.run is None
        assert logger.project == "test"

    def test_step_timer(self):
        logger = DistTrainWandbLogger()
        logger.start_step_timer()
        elapsed = logger.get_step_elapsed_ms()
        assert elapsed >= 0.0

    def test_log_metrics_no_run(self):
        """Should not crash when run is None."""
        logger = DistTrainWandbLogger()
        metrics = DistTrainMetrics(step=1, loss=2.0)
        logger.log_metrics(metrics)  # Should be a no-op

    def test_finish_no_run(self):
        """Should not crash when finishing without init."""
        logger = DistTrainWandbLogger()
        logger.finish()  # Should be a no-op


class TestDistTrainLoggerFactory:
    """Tests for logger factory function."""

    def test_create_logger(self):
        logger = create_disttrain_logger(
            framework="fsdp2",
            num_gpus=2,
            model_name="meta-llama/Llama-3.1-8B",
        )
        assert logger.project == "disttrain"
        assert logger.group == "fsdp2"
        assert "fsdp2" in logger.run_name
        assert "fsdp2" in logger.tags
