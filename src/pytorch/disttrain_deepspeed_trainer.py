"""DeepSpeed ZeRO-3 distributed training for DistTrain project.

Fine-tunes Llama 3.1 8B using DeepSpeed ZeRO-3 via HuggingFace Accelerate.

Launch: accelerate launch --config_file configs/accelerate_config.yaml \
            src/pytorch/disttrain-deepspeed-trainer.py
"""

import argparse
import os
import sys
import time

import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DeepSpeedPlugin
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.pytorch import disttrain_data_utils as data_utils
from src.pytorch import disttrain_profiler_utils as profiler_utils
from src.mlops import disttrain_wandb_logger as wandb_logger


def load_deepspeed_config(config_path: str = "configs/fsdp_config.yaml") -> dict:
    """Load training config (reuses fsdp_config for consistent hyperparams)."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def train_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    accelerator: Accelerator,
    logger: wandb_logger.DistTrainWandbLogger,
    config: dict,
    epoch: int,
):
    """Run one training epoch with DeepSpeed backend."""
    model.train()
    total_loss = 0.0
    num_steps = 0
    log_interval = config["logging"]["log_interval"]
    max_seq_length = config["training"]["max_seq_length"]
    batch_size = config["training"]["per_device_batch_size"]

    for step, batch in enumerate(dataloader):
        logger.start_step_timer()

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        with accelerator.accumulate(model):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        step_time_ms = logger.get_step_elapsed_ms()
        total_loss += loss.item()
        num_steps += 1

        if accelerator.is_main_process and step % log_interval == 0:
            mem = profiler_utils.DistTrainGPUMemoryStats.capture(accelerator.local_process_index)
            tokens_per_sec = (batch_size * max_seq_length) / (step_time_ms / 1000.0) if step_time_ms > 0 else 0

            metrics = wandb_logger.DistTrainMetrics(
                step=epoch * len(dataloader) + step,
                loss=loss.item(),
                learning_rate=scheduler.get_last_lr()[0],
                throughput_tokens_per_sec=tokens_per_sec,
                throughput_samples_per_sec=batch_size / (step_time_ms / 1000.0) if step_time_ms > 0 else 0,
                gpu_memory_allocated_gb=mem.allocated_gb,
                gpu_memory_reserved_gb=mem.reserved_gb,
                step_time_ms=step_time_ms,
            )
            logger.log_metrics(metrics)

            print(
                f"[DeepSpeed][Epoch {epoch}][Step {step}/{len(dataloader)}] "
                f"loss={loss.item():.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} "
                f"tok/s={tokens_per_sec:.0f} "
                f"mem={mem.allocated_gb:.1f}GB "
                f"step={step_time_ms:.0f}ms"
            )

    return total_loss / max(num_steps, 1)


def main():
    parser = argparse.ArgumentParser(description="DistTrain DeepSpeed Trainer")
    parser.add_argument("--config", type=str, default="configs/fsdp_config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_deepspeed_config(args.config)

    # Accelerate handles distributed setup
    accelerator = Accelerator(
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        mixed_precision="bf16",
    )

    if accelerator.is_main_process:
        print(
            f"DistTrain DeepSpeed ZeRO-3 | "
            f"num_processes={accelerator.num_processes} | "
            f"model={config['model']['name']}"
        )

    # Data
    data_config = data_utils.DistTrainDataConfig(
        dataset_name=config["dataset"]["name"],
        max_samples=config["dataset"]["max_samples"],
        max_seq_length=config["training"]["max_seq_length"],
        model_name=config["model"]["name"],
        per_device_batch_size=config["training"]["per_device_batch_size"],
    )
    dataloader, tokenizer = data_utils.create_disttrain_dataloader(
        data_config,
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
    )

    # Model
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["name"],
        torch_dtype=torch.bfloat16,
        use_cache=False,
    )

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

    # Prepare with Accelerate (applies DeepSpeed wrapping)
    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    # W&B Logger
    logger = wandb_logger.create_disttrain_logger(
        framework="deepspeed",
        num_gpus=accelerator.num_processes,
        model_name=config["model"]["name"],
        config=config,
    )
    if accelerator.is_main_process:
        logger.init()

    try:
        for epoch in range(config["training"]["max_epochs"]):
            avg_loss = train_epoch(
                model, dataloader, optimizer, scheduler,
                accelerator, logger, config, epoch,
            )
            if accelerator.is_main_process:
                print(f"Epoch {epoch} complete | avg_loss={avg_loss:.4f}")

                save_dir = config["checkpointing"]["save_dir"].replace("fsdp", "deepspeed")
                os.makedirs(save_dir, exist_ok=True)
                torch.save(
                    {"epoch": epoch, "avg_loss": avg_loss},
                    os.path.join(save_dir, f"metadata_epoch{epoch}.pt"),
                )

        if accelerator.is_main_process:
            mem = profiler_utils.DistTrainGPUMemoryStats.capture(accelerator.local_process_index)
            logger.log_summary({
                "final_loss": avg_loss,
                "peak_memory_gb": mem.max_allocated_gb,
                "world_size": accelerator.num_processes,
            })
    finally:
        if accelerator.is_main_process:
            logger.finish()


if __name__ == "__main__":
    main()
