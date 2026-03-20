"""MLflow model registry for DistTrain.

Registers fine-tuned checkpoints with training metadata.
"""

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient


def register_disttrain_model(
    model_path: str,
    model_name: str = "disttrain-llama",
    framework: str = "fsdp2",
    metrics: dict | None = None,
    params: dict | None = None,
    tags: dict | None = None,
) -> str:
    """Register a trained model in MLflow model registry.

    Returns:
        Model version URI
    """
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))

    with mlflow.start_run(run_name=f"disttrain-{framework}") as run:
        # Log parameters
        if params:
            mlflow.log_params(params)

        # Log metrics
        if metrics:
            mlflow.log_metrics(metrics)

        # Log tags
        mlflow.set_tags({
            "framework": framework,
            "project": "disttrain",
            **(tags or {}),
        })

        # Log model
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=None,
            artifacts={"model_path": model_path},
            registered_model_name=model_name,
        )

        run_id = run.info.run_id

    print(f"Model registered: {model_name} (run_id={run_id})")
    return f"runs:/{run_id}/model"


def main():
    parser = argparse.ArgumentParser(description="DistTrain MLflow Registration")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--framework", type=str, choices=["fsdp2", "deepspeed", "jax"], required=True)
    parser.add_argument("--loss", type=float, default=None)
    parser.add_argument("--throughput", type=float, default=None)
    parser.add_argument("--peak-memory-gb", type=float, default=None)
    args = parser.parse_args()

    metrics = {}
    if args.loss is not None:
        metrics["final_loss"] = args.loss
    if args.throughput is not None:
        metrics["throughput_tokens_per_sec"] = args.throughput
    if args.peak_memory_gb is not None:
        metrics["peak_memory_gb"] = args.peak_memory_gb

    register_disttrain_model(
        model_path=args.model_path,
        framework=args.framework,
        metrics=metrics,
    )


if __name__ == "__main__":
    main()
