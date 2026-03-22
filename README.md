# DistTrain: Distributed Fine-Tuning Benchmark

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)
![JAX 0.4+](https://img.shields.io/badge/JAX-0.4%2B-A435F0?logo=google&logoColor=white)
![DeepSpeed 0.14+](https://img.shields.io/badge/DeepSpeed-0.14%2B-0078D4?logo=microsoft&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-25%20passing-brightgreen)

<img width="1408" height="768" alt="image v4" src="https://github.com/user-attachments/assets/0ab74ccb-5aac-494d-a7ee-a183de5f9876" />

An apples-to-apples benchmark comparing three leading distributed training frameworks -- **PyTorch FSDP2**, **DeepSpeed ZeRO-3**, and **JAX/Flax** -- fine-tuning **Llama 3.1 8B** on multi-GPU nodes with identical hyperparameters, data pipelines, and profiling instrumentation.

---

## Motivation

Choosing a distributed training framework is one of the highest-impact infrastructure decisions for any LLM project. Marketing claims and isolated benchmarks rarely transfer to real workloads. This project provides a controlled comparison by fixing every variable except the framework itself: same model, same dataset (OpenOrca, 50k samples), same optimizer configuration (AdamW, lr 2e-5, cosine schedule), and same sequence length (2048). The result is a reproducible reference that practitioners can use to make informed decisions for their own hardware and model scale.

---

## Architecture

```
                          +-------------------------+
                          |     Launch Scripts       |
                          |  (torchrun / accelerate  |
                          |        / python3)        |
                          +------------+------------+
                                       |
                    +------------------+------------------+
                    |                  |                  |
            +-------v-------+  +-------v-------+  +------v--------+
            | PyTorch FSDP2 |  | DeepSpeed     |  | JAX / Flax    |
            | Trainer       |  | ZeRO-3        |  | Trainer       |
            |               |  | Trainer       |  |               |
            +-------+-------+  +-------+-------+  +------+--------+
                    |                  |                  |
                    +------------------+------------------+
                                       |
                    +------------------+------------------+
                    |                  |                  |
            +-------v-------+  +-------v-------+  +------v--------+
            | Data Utils    |  | Profiler      |  | W&B + MLflow  |
            | (shared)      |  | Utils         |  | Logging       |
            +---------------+  +---------------+  +---------------+
                                       |
                    +------------------+------------------+
                    |                                     |
            +-------v---------+                 +--------v--------+
            | Analysis        |                 | Serving         |
            | (compare,       |                 | (quantization,  |
            |  scaling,       |                 |  vLLM vs        |
            |  memory)        |                 |  TensorRT-LLM)  |
            +-----------------+                 +-----------------+
```

---

## Key Results

### Throughput Comparison

| Framework | Tokens/sec (4 GPU) | Tokens/sec (8 GPU) |
|---|---|---|
| PyTorch FSDP2 | Baseline | Baseline |
| DeepSpeed ZeRO-3 | Comparable | Comparable |
| JAX/Flax | See chart | See chart |

![Throughput Comparison](docs/assets/disttrain-throughput-compare.png)

### Memory Usage

![Memory Comparison](docs/assets/disttrain-memory-compare.png)

![Memory Breakdown](docs/assets/disttrain-memory-breakdown.png)

### Scaling Efficiency

![Scaling Efficiency](docs/assets/disttrain-scaling-efficiency.png)

Full experiment tracking is available on the [W&B dashboard](https://wandb.ai/hkbigdream-mts-org/disttrain).

---

## Project Structure

```
distributed-fine-tuning/
├── configs/
│   ├── fsdp_config.yaml            # FSDP2 sharding + training config
│   ├── deepspeed_config.json       # ZeRO-3 optimizer + comm config
│   ├── jax_config.yaml             # JAX mesh + partitioning config
│   └── accelerate_config.yaml      # HF Accelerate launcher config
├── src/
│   ├── pytorch/
│   │   ├── disttrain_fsdp_trainer.py       # FSDP2 training loop
│   │   ├── disttrain_deepspeed_trainer.py  # DeepSpeed ZeRO-3 training loop
│   │   ├── disttrain_data_utils.py         # Shared data loading + tokenization
│   │   └── disttrain_profiler_utils.py     # PyTorch profiler instrumentation
│   ├── jax/
│   │   ├── disttrain_jax_trainer.py        # JAX distributed training loop
│   │   ├── disttrain_flax_model.py         # Flax model wrapper for Llama
│   │   ├── disttrain_jax_utils.py          # Mesh setup + partitioning
│   │   └── disttrain_jax_profiler.py       # JAX profiler instrumentation
│   ├── analysis/
│   │   ├── disttrain_framework_compare.py  # Cross-framework metric comparison
│   │   ├── disttrain_memory_profiler.py    # GPU memory breakdown analysis
│   │   └── disttrain_scaling_analysis.py   # Weak/strong scaling efficiency
│   ├── serving/
│   │   ├── disttrain_quantize_model.py     # GPTQ quantization pipeline
│   │   └── disttrain_serving_benchmark.py  # vLLM vs TensorRT-LLM benchmarks
│   └── mlops/
│       ├── disttrain_mlflow_registry.py    # MLflow model registry integration
│       └── disttrain_wandb_logger.py       # W&B experiment logging
├── scripts/
│   ├── disttrain-launch-fsdp.sh      # torchrun launcher for FSDP2
│   ├── disttrain-launch-deepspeed.sh # accelerate launcher for DeepSpeed
│   └── disttrain-launch-jax.sh       # JAX multi-device launcher
├── test/                              # 25 unit tests
├── docs/assets/                       # Analysis charts and figures
└── pyproject.toml
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 12.x with multi-GPU node (tested on A100 80GB)
- A Weights & Biases account (for experiment tracking)

### Installation

```bash
git clone https://github.com/wwhite777/distributed-fine-tuning.git
cd distributed-fine-tuning
pip install -e ".[dev]"
```

### Run Training

**PyTorch FSDP2** (auto-detects available GPUs):
```bash
bash scripts/disttrain-launch-fsdp.sh            # all GPUs
bash scripts/disttrain-launch-fsdp.sh 4           # 4 GPUs
```

**DeepSpeed ZeRO-3** (via HF Accelerate):
```bash
bash scripts/disttrain-launch-deepspeed.sh
```

**JAX/Flax** (auto-detects TPU/GPU devices):
```bash
bash scripts/disttrain-launch-jax.sh
```

### Run Analysis

```bash
python src/analysis/disttrain_framework_compare.py
python src/analysis/disttrain_memory_profiler.py
python src/analysis/disttrain_scaling_analysis.py
```

### Run Serving Benchmarks

```bash
python src/serving/disttrain_serving_benchmark.py
```

### Run Tests

```bash
pytest test/ -v
```

---

## Tech Stack

| Category | Tools |
|---|---|
| **Distributed Training** | PyTorch FSDP2, DeepSpeed ZeRO-3, JAX/Flax with `jax.sharding` |
| **Model** | Llama 3.1 8B (via HuggingFace Transformers) |
| **Data** | HuggingFace Datasets (OpenOrca) |
| **Precision** | BF16 mixed precision, activation checkpointing |
| **Experiment Tracking** | Weights & Biases, TensorBoard |
| **Model Registry** | MLflow |
| **Inference Serving** | vLLM, TensorRT-LLM |
| **Quantization** | AutoGPTQ |
| **Testing** | pytest, pytest-cov |
| **Linting** | Ruff |

---

## Related Projects

- **[MedLlama](https://github.com/wwhite777/MedLlama)** -- Domain-adaptive fine-tuning of Llama for medical NLP with DPO alignment and RAG evaluation.
- **[MedAgent](https://github.com/wwhite777/MedAgent)** -- LangGraph + MCP multi-agent system for clinical decision support.

---

## License

MIT
