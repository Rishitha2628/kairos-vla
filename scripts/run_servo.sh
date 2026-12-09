#!/bin/bash
# Hand-off reach: the world model (world_model4) corrects up to 8 times, then up to 10 direct moves along the
# distance probe's handle direction (hands it reads within 10 cm), on the same 50 new-position scenes.
cd "$(dirname "$0")/.."
.venv/bin/python src/auto_resume.py --done outputs/eval/.never -- \
  .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/stage3_eval.py \
  --model-dir outputs/smolvla_baseline/final --world-model outputs/world_model4 --variant position --episodes 50 \
  --refine-steps 8 --min-gain 0.3 --stop-at 2 --servo-steps 10 --servo-max-dist 10
echo "== done $(date)"
