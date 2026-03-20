"""Reusable W&B logging wrapper for all DistTrain trainers."""

import time
from dataclasses import dataclass, field

import wandb


@dataclass
class DistTrainMetrics:
    """Container for training metrics logged to W&B."""

    step: int = 0
    loss: float = 0.0
    learning_rate: float = 0.0
    throughput_tokens_per_sec: float = 0.0
    throughput_samples_per_sec: float = 0.0
    gpu_memory_allocated_gb: float = 0.0
    gpu_memory_reserved_gb: float = 0.0
    gpu_utilization_pct: float = 0.0
    communication_time_ms: float = 0.0
    compute_time_ms: float = 0.0
    step_time_ms: float = 0.0
    extra: dict = field(default_factory=dict)


class DistTrainWandbLogger:
    """W&B logger with consistent metrics across all frameworks."""

    def __init__(
        self,
        project: str = "disttrain",
        group: str = "default",
        run_name: str | None = None,
        config: dict | None = None,
        tags: list[str] | None = None,
    ):
        self.project = project
        self.group = group
        self.run = None
        self.run_name = run_name
        self.config = config or {}
        self.tags = tags or []
        self._step_start_time = None

    def init(self) -> None:
        """Initialize W&B run."""
        self.run = wandb.init(
            project=self.project,
            group=self.group,
            name=self.run_name,
            config=self.config,
            tags=self.tags,
        )

    def start_step_timer(self) -> None:
        """Mark the beginning of a training step."""
        self._step_start_time = time.perf_counter()

    def get_step_elapsed_ms(self) -> float:
        """Get elapsed time since start_step_timer() in milliseconds."""
        if self._step_start_time is None:
            return 0.0
        return (time.perf_counter() - self._step_start_time) * 1000.0

    def log_metrics(self, metrics: DistTrainMetrics) -> None:
        """Log training metrics to W&B."""
        if self.run is None:
            return

        log_dict = {
            "train/loss": metrics.loss,
            "train/learning_rate": metrics.learning_rate,
            "perf/throughput_tokens_per_sec": metrics.throughput_tokens_per_sec,
            "perf/throughput_samples_per_sec": metrics.throughput_samples_per_sec,
            "perf/step_time_ms": metrics.step_time_ms,
            "gpu/memory_allocated_gb": metrics.gpu_memory_allocated_gb,
            "gpu/memory_reserved_gb": metrics.gpu_memory_reserved_gb,
            "gpu/utilization_pct": metrics.gpu_utilization_pct,
            "comm/communication_time_ms": metrics.communication_time_ms,
            "comm/compute_time_ms": metrics.compute_time_ms,
        }
        log_dict.update(metrics.extra)
        self.run.log(log_dict, step=metrics.step)

    def log_summary(self, summary: dict) -> None:
        """Log summary metrics at the end of training."""
        if self.run is None:
            return
        for key, value in summary.items():
            self.run.summary[key] = value

    def finish(self) -> None:
        """Finish the W&B run."""
        if self.run is not None:
            self.run.finish()
            self.run = None


def create_disttrain_logger(
    framework: str,
    num_gpus: int,
    model_name: str,
    config: dict | None = None,
) -> DistTrainWandbLogger:
    """Factory function to create a logger with standard naming."""
    run_name = f"{framework}-{num_gpus}gpu"
    tags = [framework, f"{num_gpus}gpu", model_name.split("/")[-1]]
    merged_config = {
        "framework": framework,
        "num_gpus": num_gpus,
        "model_name": model_name,
    }
    if config:
        merged_config.update(config)

    return DistTrainWandbLogger(
        project="disttrain",
        group=framework,
        run_name=run_name,
        config=merged_config,
        tags=tags,
    )
