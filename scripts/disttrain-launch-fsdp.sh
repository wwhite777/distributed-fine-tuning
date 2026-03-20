#!/bin/bash
# Launch FSDP2 distributed training
# Usage: bash scripts/disttrain-launch-fsdp.sh [NUM_GPUS] [--dry-run]

NUM_GPUS=${1:-$(nvidia-smi -L 2>/dev/null | wc -l)}
EXTRA_ARGS="${@:2}"

echo "=== DistTrain FSDP2 Launch ==="
echo "GPUs: ${NUM_GPUS}"
echo "Config: configs/fsdp_config.yaml"

torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port=29500 \
    src/pytorch/disttrain-fsdp-trainer.py \
    --config configs/fsdp_config.yaml \
    ${EXTRA_ARGS}
