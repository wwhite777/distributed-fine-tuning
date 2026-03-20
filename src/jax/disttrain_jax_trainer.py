"""JAX/Flax distributed training for DistTrain project.

Fine-tunes Llama 3.1 8B using JAX with mesh-based sharding
for FSDP-equivalent data parallelism.

Launch: python src/jax/disttrain-jax-trainer.py [--config configs/jax_config.yaml]
"""

import argparse
import os
import sys
import time

import jax
import jax.numpy as jnp
import optax
import yaml
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.jax import disttrain_jax_utils as jax_utils
from src.jax import disttrain_flax_model as flax_model
from src.jax import disttrain_jax_profiler as jax_profiler
from src.mlops import disttrain_wandb_logger as wandb_logger


def load_jax_config(config_path: str = "configs/jax_config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def create_disttrain_optimizer(config: dict, total_steps: int):
    """Create Optax optimizer with warmup cosine decay schedule."""
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config["training"]["learning_rate"],
        warmup_steps=config["training"]["warmup_steps"],
        decay_steps=total_steps,
        end_value=config["training"]["learning_rate"] * 0.1,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(config["training"]["gradient_clipping"]),
        optax.adamw(learning_rate=schedule, weight_decay=config["training"]["weight_decay"]),
    )
    return optimizer, schedule


def cross_entropy_loss(logits, labels, attention_mask=None):
    """Compute cross-entropy loss for causal LM, ignoring padding (-100)."""
    # Shift logits and labels for next-token prediction
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    # Create mask for valid tokens (not -100)
    valid_mask = shift_labels != -100
    # Replace -100 with 0 for gathering (won't affect loss due to mask)
    safe_labels = jnp.where(valid_mask, shift_labels, 0)

    # Compute log softmax
    log_probs = jax.nn.log_softmax(shift_logits, axis=-1)
    # Gather log probs for target tokens
    token_log_probs = jnp.take_along_axis(
        log_probs, safe_labels[:, :, None], axis=-1
    ).squeeze(-1)

    # Apply mask and compute mean
    masked_log_probs = token_log_probs * valid_mask
    loss = -masked_log_probs.sum() / valid_mask.sum()
    return loss


def create_disttrain_train_step(model, optimizer):
    """Create a JIT-compiled training step function."""

    @jax.jit
    def train_step(params, opt_state, batch):
        def loss_fn(p):
            outputs = model.module.apply(
                {"params": p},
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            return cross_entropy_loss(
                outputs.logits, batch["labels"], batch["attention_mask"]
            )

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss

    return train_step


def create_disttrain_train_step_manual(optimizer):
    """Create train step for manually converted models (dict params)."""

    @jax.jit
    def train_step(params, opt_state, batch, apply_fn):
        def loss_fn(p):
            # For manually loaded models, we need a custom forward pass
            # This is a placeholder — actual implementation depends on model structure
            logits = apply_fn(p, batch["input_ids"])
            return cross_entropy_loss(logits, batch["labels"])

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss

    return train_step


def main():
    parser = argparse.ArgumentParser(description="DistTrain JAX Trainer")
    parser.add_argument("--config", type=str, default="configs/jax_config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_jax_config(args.config)
    num_devices = len(jax.devices())
    print(f"DistTrain JAX | devices={num_devices} | backend={jax.default_backend()}")
    print(f"Model: {config['model']['name']}")

    # Mesh
    mesh = jax_utils.create_disttrain_device_mesh()
    sharding_specs = jax_utils.get_disttrain_sharding_specs(mesh)

    # Data
    jax_config = jax_utils.DistTrainJAXConfig(
        model_name=config["model"]["name"],
        dataset_name=config["dataset"]["name"],
        max_samples=config["dataset"]["max_samples"],
        max_seq_length=config["training"]["max_seq_length"],
        per_device_batch_size=config["training"]["per_device_batch_size"],
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        warmup_steps=config["training"]["warmup_steps"],
        max_epochs=config["training"]["max_epochs"],
    )
    batch_iterator_fn, total_steps, tokenizer = jax_utils.create_disttrain_jax_dataloader(
        jax_config, mesh
    )

    # Model
    print("Loading model...")
    model = flax_model.load_disttrain_flax_model(
        config["model"]["name"], mesh, dtype=jnp.bfloat16
    )

    # Determine if HF model or manual dict
    if hasattr(model, "params"):
        params = model.params
        has_hf_model = True
    else:
        params = model
        has_hf_model = False

    # Shard parameters
    params = flax_model.shard_disttrain_params(params, mesh)
    num_params = flax_model.count_disttrain_model_params(params)
    mem_gb = flax_model.estimate_disttrain_model_memory_gb(params)
    print(f"Parameters: {num_params / 1e9:.2f}B | Memory: {mem_gb:.2f} GB")

    # Optimizer
    optimizer, schedule = create_disttrain_optimizer(config, total_steps)
    opt_state = optimizer.init(params)

    # Train step
    if has_hf_model:
        train_step = create_disttrain_train_step(model, optimizer)
    else:
        train_step = create_disttrain_train_step_manual(optimizer)

    # W&B Logger
    logger = wandb_logger.create_disttrain_logger(
        framework="jax",
        num_gpus=num_devices,
        model_name=config["model"]["name"],
        config=config,
    )
    logger.init()

    # Profiler
    profiler = jax_profiler.DistTrainJAXProfiler(
        log_dir=config["profiling"]["log_dir"],
        profile_steps=config["profiling"].get("profile_steps", []),
    )

    # Training loop
    log_interval = config["logging"]["log_interval"]
    print(f"Starting training | total_steps={total_steps}")

    try:
        for epoch in range(config["training"]["max_epochs"]):
            total_loss = 0.0
            num_steps = 0

            for step, batch in enumerate(batch_iterator_fn()):
                logger.start_step_timer()
                profiler.maybe_start_trace(step)

                if has_hf_model:
                    params, opt_state, loss = train_step(params, opt_state, batch)
                else:
                    params, opt_state, loss = train_step(
                        params, opt_state, batch, lambda p, x: None  # placeholder
                    )

                # Block until computation is done (for timing)
                loss_val = float(loss)
                step_time_ms = logger.get_step_elapsed_ms()

                profiler.maybe_stop_trace(step)
                total_loss += loss_val
                num_steps += 1

                if step % log_interval == 0:
                    tokens_per_sec = (
                        jax_config.per_device_batch_size
                        * num_devices
                        * jax_config.max_seq_length
                        / (step_time_ms / 1000.0)
                    ) if step_time_ms > 0 else 0

                    lr = float(schedule(step))
                    metrics = wandb_logger.DistTrainMetrics(
                        step=epoch * total_steps + step,
                        loss=loss_val,
                        learning_rate=lr,
                        throughput_tokens_per_sec=tokens_per_sec,
                        step_time_ms=step_time_ms,
                    )
                    logger.log_metrics(metrics)

                    print(
                        f"[JAX][Epoch {epoch}][Step {step}/{total_steps}] "
                        f"loss={loss_val:.4f} lr={lr:.2e} "
                        f"tok/s={tokens_per_sec:.0f} "
                        f"step={step_time_ms:.0f}ms"
                    )

                if args.dry_run and step >= 5:
                    break

            avg_loss = total_loss / max(num_steps, 1)
            print(f"Epoch {epoch} complete | avg_loss={avg_loss:.4f}")

            # Save checkpoint
            save_dir = config["checkpointing"]["save_dir"]
            os.makedirs(save_dir, exist_ok=True)

        logger.log_summary({
            "final_loss": avg_loss,
            "num_devices": num_devices,
            "backend": jax.default_backend(),
            "total_params_b": num_params / 1e9,
        })

    finally:
        logger.finish()

    print("Training complete.")


if __name__ == "__main__":
    main()
