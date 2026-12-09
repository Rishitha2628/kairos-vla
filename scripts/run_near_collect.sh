#!/bin/bash
# Sharper reach, step 1: near-handle practice data (collect_rollouts.py --near), no expert.
# 60 scenes in the demo range (hands start near the handles), then 60 anywhere in +-10 cm / +-45 deg.
cd "$(dirname "$0")/.."
for v in "standard 500000 60" "wide 600000 120"; do
  set -- $v
  .venv/bin/python src/auto_resume.py --done outputs/eval/.never -- \
    .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/collect_rollouts.py \
    --model-dir outputs/smolvla_baseline/final --near --variant $1 --seed-start $2 --episodes $3 --out outputs/near
done
