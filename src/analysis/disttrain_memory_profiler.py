"""GPU memory breakdown analysis for DistTrain.

Analyzes where GPU memory goes during training:
parameters, gradients, optimizer states, activations, communication buffers.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def estimate_disttrain_memory_breakdown(
    num_params_b: float,
    dtype_bytes: int = 2,  # bf16
    optimizer: str = "adamw",
    num_gpus: int = 1,
    sharding: str = "fsdp",
    activation_checkpointing: bool = True,
    batch_size: int = 4,
    seq_length: int = 2048,
    hidden_size: int = 4096,
    num_layers: int = 32,
) -> dict:
    """Estimate memory breakdown for a training configuration.

    Returns dict with memory components in GB.
    """
    param_bytes = num_params_b * 1e9 * dtype_bytes
    grad_bytes = num_params_b * 1e9 * dtype_bytes
    # AdamW: 2 states (m, v) in fp32
    opt_state_bytes = num_params_b * 1e9 * 4 * 2 if optimizer == "adamw" else 0

    # Activation memory estimate (rough)
    # Per-layer: batch_size * seq_length * hidden_size * dtype_bytes * ~10 tensors
    act_per_layer = batch_size * seq_length * hidden_size * dtype_bytes * 10
    if activation_checkpointing:
        # Only store activations for 1 layer at a time during backward
        activation_bytes = act_per_layer * 2
    else:
        activation_bytes = act_per_layer * num_layers

    # Communication buffers (~5% of params for FSDP/DeepSpeed)
    comm_bytes = param_bytes * 0.05

    # Apply sharding
    if sharding in ("fsdp", "deepspeed_zero3"):
        param_bytes /= num_gpus
        grad_bytes /= num_gpus
        opt_state_bytes /= num_gpus
    elif sharding == "ddp":
        pass  # No sharding of params/optimizer

    breakdown = {
        "Parameters": param_bytes / (1024**3),
        "Gradients": grad_bytes / (1024**3),
        "Optimizer States": opt_state_bytes / (1024**3),
        "Activations": activation_bytes / (1024**3),
        "Comm Buffers": comm_bytes / (1024**3),
    }
    breakdown["Total"] = sum(breakdown.values())
    return breakdown


def plot_disttrain_memory_breakdown(
    breakdowns: dict[str, dict],
    output_path: str,
) -> None:
    """Plot stacked bar chart of memory breakdown across configurations."""
    configs = list(breakdowns.keys())
    components = ["Parameters", "Gradients", "Optimizer States", "Activations", "Comm Buffers"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(configs))
    width = 0.5
    bottom = np.zeros(len(configs))

    for comp, color in zip(components, colors):
        values = [breakdowns[c].get(comp, 0) for c in configs]
        ax.bar(x, values, width, bottom=bottom, label=comp, color=color)
        bottom += np.array(values)

    ax.set_ylabel("GPU Memory (GB)")
    ax.set_title("GPU Memory Breakdown by Component")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha="right")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved memory breakdown chart: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="DistTrain Memory Profiler")
    parser.add_argument("--output-dir", type=str, default="docs/assets")
    parser.add_argument("--num-params-b", type=float, default=8.0)
    parser.add_argument("--num-gpus", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Compare configurations
    configs = {
        f"FSDP2\n({args.num_gpus} GPU)": estimate_disttrain_memory_breakdown(
            args.num_params_b, num_gpus=args.num_gpus, sharding="fsdp", activation_checkpointing=True
        ),
        f"DeepSpeed ZeRO-3\n({args.num_gpus} GPU)": estimate_disttrain_memory_breakdown(
            args.num_params_b, num_gpus=args.num_gpus, sharding="deepspeed_zero3", activation_checkpointing=True
        ),
        f"DDP\n({args.num_gpus} GPU)": estimate_disttrain_memory_breakdown(
            args.num_params_b, num_gpus=args.num_gpus, sharding="ddp", activation_checkpointing=True
        ),
        f"FSDP2 no ckpt\n({args.num_gpus} GPU)": estimate_disttrain_memory_breakdown(
            args.num_params_b, num_gpus=args.num_gpus, sharding="fsdp", activation_checkpointing=False
        ),
    }

    # Print table
    print(f"\nMemory Breakdown (Llama {args.num_params_b}B, {args.num_gpus} GPUs):")
    print("-" * 80)
    header = f"{'Config':<25}" + "".join(f"{'  ' + c:<12}" for c in list(configs.values())[0].keys())
    print(header)
    print("-" * 80)

    for name, breakdown in configs.items():
        row = f"{name.replace(chr(10), ' '):<25}"
        for val in breakdown.values():
            row += f"{val:>10.1f}  "
        print(row)

    # Plot
    plot_disttrain_memory_breakdown(
        configs,
        os.path.join(args.output_dir, "disttrain-memory-breakdown.png"),
    )


if __name__ == "__main__":
    main()
