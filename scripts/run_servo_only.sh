#!/bin/bash
# Probe servo without the world-model CEM corrections (they moved about a third of the hands further away),
# up to 15 moves, trusting the probe up to 15 cm, then each arm back to the pose the probe rated closest.
cd "$(dirname "$0")/.."
nice -n 19 ionice -c 3 .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/stage3_eval.py \
  --model-dir outputs/smolvla_baseline/final --world-model outputs/world_model4 --variant position --episodes 50 \
  --refine-steps 0 --servo-steps 15 --servo-max-dist 15 --stop-at 2 --probe-best
echo "== done $(date)"
