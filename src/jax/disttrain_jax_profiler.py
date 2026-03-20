"""JAX profiling utilities for DistTrain."""

import os


class DistTrainJAXProfiler:
    """Manages JAX profiling traces for specific training steps."""

    def __init__(self, log_dir: str = "./logs/jax", profile_steps: list[int] | None = None):
        self.log_dir = log_dir
        self.profile_steps = set(profile_steps or [])
        self._tracing = False
        os.makedirs(log_dir, exist_ok=True)

    def maybe_start_trace(self, step: int) -> None:
        """Start a JAX profiler trace if this step should be profiled."""
        if step in self.profile_steps and not self._tracing:
            try:
                import jax
                jax.profiler.start_trace(self.log_dir)
                self._tracing = True
            except Exception:
                pass

    def maybe_stop_trace(self, step: int) -> None:
        """Stop JAX profiler trace if currently tracing and step is the last profiled step."""
        if self._tracing and step == max(self.profile_steps, default=-1):
            try:
                import jax
                jax.profiler.stop_trace()
                self._tracing = False
            except Exception:
                pass

    def stop_trace(self) -> None:
        """Force stop any active trace."""
        if self._tracing:
            try:
                import jax
                jax.profiler.stop_trace()
            except Exception:
                pass
            self._tracing = False
