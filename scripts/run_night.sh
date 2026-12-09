#!/bin/bash
# Success-rate experiments, one after another. All: 50 new-position scenes, world_model4 probe,
# no world-model CEM step, probe servo (15 moves, stop at 2 cm).
cd "$(dirname "$0")/.."
BASE="--model-dir outputs/smolvla_baseline/final --world-model outputs/world_model4 --variant position --episodes 50 --refine-steps 0 --servo-steps 15 --servo-max-dist 15 --stop-at 2"
run() { echo "== $* $(date)"; nice -n 19 ionice -c 3 .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/stage3_eval.py $BASE "$@"; }
run --probe-best --retry-dist 4 --max-grasps 3   # retry after a missed grab
run --probe-best --lift 8                        # scripted straight lift after closing
run --oracle --servo-max-dist 100                # DIAGNOSTIC: perfect reach (true offsets) -> ceiling of better reaching
echo "== done $(date)"
