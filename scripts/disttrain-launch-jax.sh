#!/bin/bash
# Launch JAX distributed training
# Usage: bash scripts/disttrain-launch-jax.sh [--dry-run]

EXTRA_ARGS="$@"

echo "=== DistTrain JAX Launch ==="
echo "Config: configs/jax_config.yaml"
echo "Devices: $(python3 -c 'import jax; print(jax.device_count())' 2>/dev/null || echo 'unknown')"

python3 src/jax/disttrain-jax-trainer.py \
    --config configs/jax_config.yaml \
    ${EXTRA_ARGS}
