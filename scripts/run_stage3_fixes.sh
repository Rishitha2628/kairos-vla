#!/bin/bash
# Stage 3 fixes on the same 50 new-position scenes: per-arm search + stop/return on the real wrist views,
# then the stop/return alone (to see which one helps). Compare with reach8: 6/50.
cd "$(dirname "$0")/.."
for extra in "--per-arm --patience 2" "--patience 2"; do
  .venv/bin/python src/auto_resume.py --done outputs/eval/.never -- \
    .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/stage3_eval.py \
    --model-dir outputs/smolvla_baseline/final --world-model outputs/world_model3 --variant position --episodes 50 \
    --refine-steps 8 $extra
done
