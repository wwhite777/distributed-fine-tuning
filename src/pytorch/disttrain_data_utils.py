"""Data loading, tokenization, and collation utilities for DistTrain PyTorch trainers."""

from dataclasses import dataclass

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer


@dataclass
class DistTrainDataConfig:
    """Configuration for data loading."""

    dataset_name: str = "Open-Orca/OpenOrca"
    dataset_subset: str | None = None
    max_samples: int = 50000
    max_seq_length: int = 2048
    model_name: str = "meta-llama/Llama-3.1-8B"
    per_device_batch_size: int = 4
    num_workers: int = 4


def load_disttrain_tokenizer(model_name: str) -> AutoTokenizer:
    """Load tokenizer with padding token configured."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def format_instruction_sample(sample: dict) -> str:
    """Format a dataset sample into instruction-following format."""
    system_prompt = sample.get("system_prompt", "")
    question = sample.get("question", sample.get("instruction", ""))
    response = sample.get("response", sample.get("output", ""))

    parts = []
    if system_prompt:
        parts.append(f"### System:\n{system_prompt}")
    parts.append(f"### User:\n{question}")
    parts.append(f"### Assistant:\n{response}")
    return "\n\n".join(parts)


def tokenize_dataset(dataset, tokenizer: AutoTokenizer, max_seq_length: int):
    """Tokenize dataset for causal LM training."""

    def tokenize_fn(examples):
        texts = []
        for i in range(len(examples.get("question", examples.get("instruction", [])))):
            sample = {k: v[i] for k, v in examples.items()}
            texts.append(format_instruction_sample(sample))

        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )
        tokenized["labels"] = tokenized["input_ids"].clone()
        # Mask padding tokens in labels
        tokenized["labels"][tokenized["attention_mask"] == 0] = -100
        return tokenized

    return dataset.map(
        tokenize_fn,
        batched=True,
        batch_size=1000,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )


class DistTrainCollator:
    """Data collator for causal LM training."""

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch = {}
        for key in features[0].keys():
            batch[key] = torch.stack([torch.tensor(f[key]) for f in features])
        return batch


def create_disttrain_dataloader(
    config: DistTrainDataConfig,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[DataLoader, AutoTokenizer]:
    """Create distributed dataloader for training.

    Returns:
        Tuple of (dataloader, tokenizer)
    """
    tokenizer = load_disttrain_tokenizer(config.model_name)

    dataset = load_dataset(
        config.dataset_name,
        config.dataset_subset,
        split="train",
    )
    if config.max_samples and len(dataset) > config.max_samples:
        dataset = dataset.select(range(config.max_samples))

    tokenized = tokenize_dataset(dataset, tokenizer, config.max_seq_length)
    tokenized.set_format("torch")

    sampler = DistributedSampler(
        tokenized,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=42,
    )

    dataloader = DataLoader(
        tokenized,
        batch_size=config.per_device_batch_size,
        sampler=sampler,
        collate_fn=DistTrainCollator(),
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    return dataloader, tokenizer
