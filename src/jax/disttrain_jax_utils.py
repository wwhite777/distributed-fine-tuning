"""JAX utilities: mesh setup, data loading, and sharding helpers for DistTrain."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


@dataclass
class DistTrainJAXConfig:
    """JAX training configuration."""

    model_name: str = "meta-llama/Llama-3.1-8B"
    dataset_name: str = "Open-Orca/OpenOrca"
    max_samples: int = 50000
    max_seq_length: int = 2048
    per_device_batch_size: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_epochs: int = 1
    gradient_clipping: float = 1.0
    log_interval: int = 10


def create_disttrain_device_mesh() -> Mesh:
    """Create a 1D device mesh for data parallelism across all available devices."""
    devices = jax.devices()
    mesh = Mesh(np.array(devices), axis_names=("data",))
    return mesh


def get_disttrain_sharding_specs(mesh: Mesh) -> dict:
    """Get standard sharding specs for data and parameters."""
    return {
        "data": NamedSharding(mesh, P("data")),
        "replicated": NamedSharding(mesh, P()),
        "param_sharded": NamedSharding(mesh, P("data", None)),
    }


def shard_batch(batch: dict, mesh: Mesh) -> dict:
    """Shard a batch of data across the data axis of the mesh."""
    data_sharding = NamedSharding(mesh, P("data"))
    sharded = {}
    for key, value in batch.items():
        if isinstance(value, np.ndarray):
            value = jnp.array(value)
        sharded[key] = jax.device_put(value, data_sharding)
    return sharded


def create_disttrain_jax_dataloader(config: DistTrainJAXConfig, mesh: Mesh):
    """Create a data iterator that yields sharded batches.

    Uses HuggingFace datasets for loading and tokenization,
    then converts to JAX arrays with proper sharding.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset(config.dataset_name, split="train")
    if config.max_samples and len(dataset) > config.max_samples:
        dataset = dataset.select(range(config.max_samples))

    def tokenize_fn(examples):
        texts = []
        for i in range(len(examples.get("question", examples.get("instruction", [])))):
            sample = {k: v[i] for k, v in examples.items()}
            question = sample.get("question", sample.get("instruction", ""))
            response = sample.get("response", sample.get("output", ""))
            texts.append(f"### User:\n{question}\n\n### Assistant:\n{response}")

        tokenized = tokenizer(
            texts, truncation=True, max_length=config.max_seq_length,
            padding="max_length", return_tensors="np",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        tokenized["labels"][tokenized["attention_mask"] == 0] = -100
        return tokenized

    tokenized = dataset.map(
        tokenize_fn, batched=True, batch_size=1000,
        remove_columns=dataset.column_names,
    )

    num_devices = len(jax.devices())
    global_batch_size = config.per_device_batch_size * num_devices

    def batch_iterator():
        indices = np.random.permutation(len(tokenized))
        for start in range(0, len(tokenized) - global_batch_size + 1, global_batch_size):
            batch_indices = indices[start : start + global_batch_size]
            batch = tokenized.select(batch_indices.tolist())
            jax_batch = {
                "input_ids": jnp.array(np.array(batch["input_ids"])),
                "attention_mask": jnp.array(np.array(batch["attention_mask"])),
                "labels": jnp.array(np.array(batch["labels"])),
            }
            yield shard_batch(jax_batch, mesh)

    total_steps = (len(tokenized) // global_batch_size) * config.max_epochs
    return batch_iterator, total_steps, tokenizer
