#!/bin/bash
# Launch DeepSpeed ZeRO-3 distributed training
# Usage: bash scripts/disttrain-launch-deepspeed.sh [--dry-run]

EXTRA_ARGS="$@"

echo "=== DistTrain DeepSpeed ZeRO-3 Launch ==="
echo "Config: configs/accelerate_config.yaml"

accelerate launch \
    --config_file configs/accelerate_config.yaml \
    src/pytorch/disttrain-deepspeed-trainer.py \
    --config configs/fsdp_config.yaml \
    ${EXTRA_ARGS}
