"""Inference serving benchmark: vLLM vs TensorRT-LLM for DistTrain."""

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class DistTrainServingResult:
    """Benchmark result for a single serving configuration."""

    engine: str
    model_path: str
    quantization: str
    concurrency: int
    throughput_tokens_per_sec: float
    avg_latency_ms: float
    p50_latency_ms: float
    p99_latency_ms: float
    num_requests: int
    total_time_sec: float


def benchmark_disttrain_vllm(
    model_path: str,
    concurrency_levels: list[int],
    num_requests: int = 100,
    max_tokens: int = 256,
) -> list[DistTrainServingResult]:
    """Benchmark vLLM serving."""
    results = []

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("vLLM not installed. Returning placeholder results.")
        for conc in concurrency_levels:
            results.append(DistTrainServingResult(
                engine="vllm", model_path=model_path, quantization="none",
                concurrency=conc, throughput_tokens_per_sec=0,
                avg_latency_ms=0, p50_latency_ms=0, p99_latency_ms=0,
                num_requests=num_requests, total_time_sec=0,
            ))
        return results

    llm = LLM(model=model_path, dtype="auto", max_model_len=2048)
    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.7)

    prompts = ["Explain the concept of distributed training in machine learning."] * num_requests

    for concurrency in concurrency_levels:
        batch_prompts = prompts[:concurrency]
        latencies = []

        start_total = time.perf_counter()
        for _ in range(num_requests // concurrency):
            start = time.perf_counter()
            outputs = llm.generate(batch_prompts, sampling_params)
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)
        total_time = time.perf_counter() - start_total

        total_tokens = sum(
            len(o.outputs[0].token_ids)
            for batch_out in [outputs]
            for o in batch_out
        ) * (num_requests // concurrency)

        latencies_arr = np.array(latencies)
        results.append(DistTrainServingResult(
            engine="vllm",
            model_path=model_path,
            quantization="none",
            concurrency=concurrency,
            throughput_tokens_per_sec=total_tokens / total_time,
            avg_latency_ms=float(latencies_arr.mean()),
            p50_latency_ms=float(np.percentile(latencies_arr, 50)),
            p99_latency_ms=float(np.percentile(latencies_arr, 99)),
            num_requests=num_requests,
            total_time_sec=total_time,
        ))
        print(f"vLLM concurrency={concurrency}: {results[-1].throughput_tokens_per_sec:.0f} tok/s")

    return results


def plot_disttrain_serving_comparison(
    results: list[DistTrainServingResult],
    output_path: str,
) -> None:
    """Plot serving benchmark comparison."""
    engines = list(set(r.engine for r in results))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for engine in engines:
        engine_results = sorted(
            [r for r in results if r.engine == engine],
            key=lambda r: r.concurrency,
        )
        concs = [r.concurrency for r in engine_results]
        throughputs = [r.throughput_tokens_per_sec for r in engine_results]
        latencies = [r.avg_latency_ms for r in engine_results]

        ax1.plot(concs, throughputs, marker="o", label=engine.upper(), linewidth=2)
        ax2.plot(concs, latencies, marker="o", label=engine.upper(), linewidth=2)

    ax1.set_xlabel("Concurrency")
    ax1.set_ylabel("Throughput (tokens/sec)")
    ax1.set_title("Serving Throughput")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Concurrency")
    ax2.set_ylabel("Avg Latency (ms)")
    ax2.set_title("Serving Latency")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved serving benchmark chart: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="DistTrain Serving Benchmark")
    parser.add_argument("--model-path", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--output-dir", type=str, default="docs/assets")
    parser.add_argument("--concurrency", type=str, default="1,10,50,100")
    parser.add_argument("--num-requests", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    concurrency_levels = [int(c) for c in args.concurrency.split(",")]

    print(f"Benchmarking model: {args.model_path}")
    print(f"Concurrency levels: {concurrency_levels}")

    all_results = []

    # vLLM benchmark
    vllm_results = benchmark_disttrain_vllm(
        args.model_path, concurrency_levels, args.num_requests
    )
    all_results.extend(vllm_results)

    # Save results
    results_path = os.path.join(args.output_dir, "disttrain-serving-results.json")
    with open(results_path, "w") as f:
        json.dump([asdict(r) for r in all_results], f, indent=2)
    print(f"Results saved to: {results_path}")

    # Plot
    if all_results:
        plot_disttrain_serving_comparison(
            all_results,
            os.path.join(args.output_dir, "disttrain-serving-benchmark.png"),
        )


if __name__ == "__main__":
    main()
