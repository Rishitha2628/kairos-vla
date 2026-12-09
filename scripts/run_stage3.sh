#!/bin/bash
# After src/encode_rollouts.py finishes: train the Stage 2/3 world models + success scorer.
cd "$(dirname "$0")/.."
until [ -f outputs/rollouts/lift_pot/vjepa2_stride4.pt ] && ! pgrep -f src/encode_rollouts.py > /dev/null; do sleep 30; done
.venv/bin/python src/thermal_guard.py -- .venv-train/bin/python src/train_world_model2.py
