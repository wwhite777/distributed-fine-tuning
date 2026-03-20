"""PyTorch FSDP2 distributed training for DistTrain project.

Fine-tunes Llama 3.1 8B using Fully Sharded Data Parallelism (FSDP2)
with mixed precision, activation checkpointing, and profiling.

Launch: torchrun --nproc_per_node=N src/pytorch/disttrain-fsdp-trainer.py
"""

import argparse
import os
import sys
import time

import torch
import torch.distributed as dist
import yaml
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.pytorch import disttrain_data_utils as data_utils
from src.pytorch import disttrain_profiler_utils as profiler_utils
from src.mlops import disttrain_wandb_logger as wandb_logger


def load_fsdp_config(config_path: str = "configs/fsdp_config.yaml") -> dict:
    """Load FSDP training configuration."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_distributed() -> tuple[int, int, int]:
    """Initialize distributed training, return (rank, local_rank, world_size)."""
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_distributed():
    """Clean up distributed training."""
    dist.destroy_process_group()


def get_transformer_layer_cls(model):
    """Get the transformer layer class for FSDP wrapping."""
    # For Llama models
    for module in model.modules():
        cls_name = type(module).__name__
        if "DecoderLayer" in cls_name:
            return type(module)
    raise ValueError("Could not find transformer decoder layer class")


def create_fsdp_model(config: dict, local_rank: int) -> FSDP:
    """Load model and wrap with FSDP2."""
    model_name = config["model"]["name"]

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        use_cache=False,  # Disable KV cache for training
    )

    # Mixed precision policy
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )

    # Auto-wrap policy: wrap each transformer layer individually
    layer_cls = get_transformer_layer_cls(model)
    auto_wrap_policy = transformer_auto_wrap_policy(
        transformer_layer_cls={layer_cls},
    )

    # Wrap with FSDP
    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mp_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=local_rank,
        use_orig_params=True,
    )

    # Apply activation checkpointing
    if config["fsdp"].get("activation_checkpointing", True):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )

        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(
                m, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            ),
            check_fn=lambda m: isinstance(m, layer_cls),
        )

    return model


def train_epoch(
    model: FSDP,
    dataloader,
    optimizer,
    scheduler,
    profiler,
    logger: wandb_logger.DistTrainWandbLogger,
    config: dict,
    rank: int,
    local_rank: int,
    epoch: int,
):
    """Run one training epoch with profiling and logging."""
    model.train()
    total_loss = 0.0
    num_steps = 0
    log_interval = config["logging"]["log_interval"]
    grad_accum_steps = config["training"]["gradient_accumulation_steps"]
    max_seq_length = config["training"]["max_seq_length"]

    for step, batch in enumerate(dataloader):
        logger.start_step_timer()

        input_ids = batch["input_ids"].to(local_rank)
        attention_mask = batch["attention_mask"].to(local_rank)
        labels = batch["labels"].to(local_rank)

        # Forward pass
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss / grad_accum_steps

        # Backward pass
        loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["gradient_clipping"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        step_time_ms = logger.get_step_elapsed_ms()
        total_loss += loss.item() * grad_accum_steps
        num_steps += 1

        # Profiler step
        if profiler is not None:
            profiler.step()

        # Logging
        if rank == 0 and step % log_interval == 0:
            mem = profiler_utils.DistTrainGPUMemoryStats.capture(local_rank)
            tokens_per_step = config["training"]["per_device_batch_size"] * max_seq_length
            tokens_per_sec = tokens_per_step / (step_time_ms / 1000.0) if step_time_ms > 0 else 0

            metrics = wandb_logger.DistTrainMetrics(
                step=epoch * len(dataloader) + step,
                loss=loss.item() * grad_accum_steps,
                learning_rate=scheduler.get_last_lr()[0],
                throughput_tokens_per_sec=tokens_per_sec,
                throughput_samples_per_sec=config["training"]["per_device_batch_size"] / (step_time_ms / 1000.0)
                if step_time_ms > 0
                else 0,
                gpu_memory_allocated_gb=mem.allocated_gb,
                gpu_memory_reserved_gb=mem.reserved_gb,
                step_time_ms=step_time_ms,
            )
            logger.log_metrics(metrics)

            print(
                f"[Epoch {epoch}][Step {step}/{len(dataloader)}] "
                f"loss={loss.item() * grad_accum_steps:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} "
                f"tok/s={tokens_per_sec:.0f} "
                f"mem={mem.allocated_gb:.1f}GB "
                f"step={step_time_ms:.0f}ms"
            )

    avg_loss = total_loss / max(num_steps, 1)
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description="DistTrain FSDP2 Trainer")
    parser.add_argument("--config", type=str, default="configs/fsdp_config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Run 5 steps only for testing")
    args = parser.parse_args()

    config = load_fsdp_config(args.config)
    rank, local_rank, world_size = setup_distributed()

    if rank == 0:
        print(f"DistTrain FSDP2 | world_size={world_size} | model={config['model']['name']}")

    # Data
    data_config = data_utils.DistTrainDataConfig(
        dataset_name=config["dataset"]["name"],
        max_samples=config["dataset"]["max_samples"],
        max_seq_length=config["training"]["max_seq_length"],
        model_name=config["model"]["name"],
        per_device_batch_size=config["training"]["per_device_batch_size"],
    )
    dataloader, tokenizer = data_utils.create_disttrain_dataloader(
        data_config, rank=rank, world_size=world_size
    )

    # Model
    model = create_fsdp_model(config, local_rank)

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    total_steps = len(dataloader) * config["training"]["max_epochs"]
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config["training"]["warmup_steps"],
        num_training_steps=total_steps,
    )

    # Profiler
    profiler = None
    if config["profiling"]["enabled"]:
        profiler = profiler_utils.create_disttrain_pytorch_profiler(
            log_dir=config["profiling"]["tensorboard_dir"],
            wait_steps=config["profiling"]["wait_steps"],
            warmup_steps=config["profiling"]["warmup_steps"],
            active_steps=config["profiling"]["active_steps"],
        )

    # W&B Logger
    logger = wandb_logger.create_disttrain_logger(
        framework="fsdp2",
        num_gpus=world_size,
        model_name=config["model"]["name"],
        config=config,
    )
    if rank == 0:
        logger.init()

    # Training
    try:
        profiler_ctx = profiler if profiler else open(os.devnull)  # noqa: SIM115
        with profiler_ctx:
            for epoch in range(config["training"]["max_epochs"]):
                dataloader.sampler.set_epoch(epoch)
                avg_loss = train_epoch(
                    model, dataloader, optimizer, scheduler,
                    profiler, logger, config, rank, local_rank, epoch,
                )
                if rank == 0:
                    print(f"Epoch {epoch} complete | avg_loss={avg_loss:.4f}")

                # Save checkpoint
                if rank == 0:
                    save_dir = config["checkpointing"]["save_dir"]
                    os.makedirs(save_dir, exist_ok=True)
                    # Use state_dict for simplicity
                    torch.save(
                        {"epoch": epoch, "avg_loss": avg_loss},
                        os.path.join(save_dir, f"metadata_epoch{epoch}.pt"),
                    )

        if rank == 0:
            mem = profiler_utils.DistTrainGPUMemoryStats.capture(local_rank)
            logger.log_summary({
                "final_loss": avg_loss,
                "peak_memory_gb": mem.max_allocated_gb,
                "world_size": world_size,
            })
    finally:
        if rank == 0:
            logger.finish()
        cleanup_distributed()


if __name__ == "__main__":
    main()
