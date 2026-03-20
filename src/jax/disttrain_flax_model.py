"""Flax NNX model utilities for DistTrain.

Handles loading pre-trained weights from HuggingFace into JAX
via the transformers FlaxAutoModelForCausalLM or manual conversion.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def load_disttrain_flax_model(model_name: str, mesh: Mesh, dtype=jnp.bfloat16):
    """Load a pre-trained model for JAX training.

    Strategy: Use HuggingFace FlaxAutoModelForCausalLM if available,
    otherwise convert PyTorch weights to JAX.
    """
    try:
        from transformers import FlaxAutoModelForCausalLM
        model = FlaxAutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            _do_init=True,
        )
        return model
    except (ImportError, OSError):
        return _load_via_pytorch_conversion(model_name, mesh, dtype)


def _load_via_pytorch_conversion(model_name: str, mesh: Mesh, dtype):
    """Fallback: load PyTorch weights and convert to JAX arrays."""
    import torch
    from transformers import AutoModelForCausalLM

    pt_model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32
    )
    state_dict = pt_model.state_dict()

    jax_params = {}
    for name, tensor in state_dict.items():
        np_array = tensor.detach().cpu().numpy()
        jax_array = jnp.array(np_array, dtype=dtype)
        # Store in nested dict following Flax convention
        keys = name.replace("model.", "").split(".")
        current = jax_params
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[keys[-1]] = jax_array

    del pt_model, state_dict
    return jax_params


def shard_disttrain_params(params, mesh: Mesh) -> dict:
    """Shard model parameters across the mesh for FSDP-like training.

    Shards large 2D weight matrices along the first axis,
    replicates biases and 1D parameters.
    """
    replicated = NamedSharding(mesh, P())
    sharded_0 = NamedSharding(mesh, P("data", None))

    def shard_leaf(path, leaf):
        if isinstance(leaf, jnp.ndarray) and leaf.ndim >= 2:
            return jax.device_put(leaf, sharded_0)
        return jax.device_put(leaf, replicated)

    return jax.tree.map_with_path(shard_leaf, params)


def count_disttrain_model_params(params) -> int:
    """Count total parameters in a JAX param tree."""
    leaves = jax.tree.leaves(params)
    return sum(leaf.size for leaf in leaves)


def estimate_disttrain_model_memory_gb(params) -> float:
    """Estimate memory usage of parameters in GB."""
    leaves = jax.tree.leaves(params)
    total_bytes = sum(leaf.size * leaf.dtype.itemsize for leaf in leaves)
    return total_bytes / (1024**3)
