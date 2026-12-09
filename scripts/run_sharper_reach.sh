#!/bin/bash
# Sharper reach, steps 2-5 (after run_near_collect.sh): 8x8 wrist features, world model 4 + distance probe,
# then the reach planner with them on the same 50 new-position scenes (compare reach8: 6/50).
cd "$(dirname "$0")/.."
while kill -0 2324052 2>/dev/null; do sleep 60; done
echo "== encode $(date)"
.venv/bin/python src/auto_resume.py --done outputs/wrist8/near.pt -- \
  .venv/bin/python src/thermal_guard.py -- .venv-train/bin/python src/encode_wrist8.py || exit 1
echo "== train $(date)"
.venv/bin/python src/auto_resume.py --done outputs/world_model4/results.json -- \
  .venv/bin/python src/thermal_guard.py -- .venv-train/bin/python src/train_world_model4.py --epochs 20 || exit 1
echo "== eval $(date)"
for extra in "--refine-steps 12 --per-arm --min-gain 0.3 --stop-at 2" "--refine-steps 8 --min-gain 0.3"; do
  .venv/bin/python src/auto_resume.py --done outputs/eval/.never -- \
    .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/stage3_eval.py \
    --model-dir outputs/smolvla_baseline/final --world-model outputs/world_model4 --variant position --episodes 50 $extra
done
echo "== done $(date)"
