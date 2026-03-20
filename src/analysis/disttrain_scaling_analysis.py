"""Scaling efficiency analysis for DistTrain.

Computes weak/strong scaling efficiency from W&B run data.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compute_strong_scaling_efficiency(
    throughputs: dict[int, float],
) -> dict[int, float]:
    """Compute strong scaling efficiency.

    Args:
        throughputs: {num_gpus: throughput_tokens_per_sec}

    Returns:
        {num_gpus: efficiency_pct}
    """
    base_gpus = min(throughputs.keys())
    base_throughput = throughputs[base_gpus]
    efficiencies = {}
    for num_gpus, throughput in throughputs.items():
        ideal = base_throughput * (num_gpus / base_gpus)
        efficiencies[num_gpus] = (throughput / ideal) * 100.0
    return efficiencies


def compute_weak_scaling_efficiency(
    throughputs_per_gpu: dict[int, float],
) -> dict[int, float]:
    """Compute weak scaling efficiency (constant work per GPU).

    Args:
        throughputs_per_gpu: {num_gpus: throughput_per_gpu}

    Returns:
        {num_gpus: efficiency_pct}
    """
    base_gpus = min(throughputs_per_gpu.keys())
    base_throughput = throughputs_per_gpu[base_gpus]
    return {
        n: (tp / base_throughput) * 100.0
        for n, tp in throughputs_per_gpu.items()
    }


def plot_disttrain_scaling(
    scaling_data: dict[str, dict[int, float]],
    output_path: str,
    title: str = "Strong Scaling Efficiency",
) -> None:
    """Plot scaling efficiency across frameworks."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"fsdp2": "#2196F3", "deepspeed": "#4CAF50", "jax": "#FF9800"}
    markers = {"fsdp2": "o", "deepspeed": "s", "jax": "^"}

    for framework, data in scaling_data.items():
        gpus = sorted(data.keys())
        effs = [data[g] for g in gpus]
        ax.plot(
            gpus, effs,
            marker=markers.get(framework, "o"),
            color=colors.get(framework, "gray"),
            label=framework.upper(),
            linewidth=2, markersize=8,
        )

    # Ideal line
    all_gpus = sorted(set(g for d in scaling_data.values() for g in d.keys()))
    ax.plot(all_gpus, [100] * len(all_gpus), "--", color="gray", alpha=0.5, label="Ideal")

    ax.set_xlabel("Number of GPUs")
    ax.set_ylabel("Efficiency (%)")
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(0, 110)
    ax.set_xticks(all_gpus)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved scaling chart: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="DistTrain Scaling Analysis")
    parser.add_argument("--output-dir", type=str, default="docs/assets")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Placeholder data (replace with actual W&B data after training)
    fsdp_throughput = {1: 2400, 2: 4500, 4: 8400}
    ds_throughput = {1: 2300, 2: 4200, 4: 7800}
    jax_throughput = {1: 2500, 2: 4800, 4: 9200}

    # Strong scaling
    scaling = {
        "fsdp2": compute_strong_scaling_efficiency(fsdp_throughput),
        "deepspeed": compute_strong_scaling_efficiency(ds_throughput),
        "jax": compute_strong_scaling_efficiency(jax_throughput),
    }

    print("Strong Scaling Efficiency (%):")
    for fw, data in scaling.items():
        print(f"  {fw}: {data}")

    plot_disttrain_scaling(
        scaling,
        os.path.join(args.output_dir, "disttrain-scaling-efficiency.png"),
    )


if __name__ == "__main__":
    main()
