#!/bin/bash
# Line up first, then move in: while a hand is >1.5 cm off to the side of its handle (probe estimate), it holds
# 4 cm short along the approach axis; 25 servo moves with 2 settle steps instead of 15 with 4. SmolVLA unchanged.
cd "$(dirname "$0")/.."
nice -n 19 ionice -c 3 .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/stage3_eval.py \
  --model-dir outputs/smolvla_baseline/final --world-model outputs/world_model4 --variant position --episodes 50 \
  --refine-steps 0 --servo-steps 25 --servo-max-dist 15 --stop-at 2 --probe-best --standoff 4 --settle 2
echo "== done $(date)"
