#!/bin/bash
# Side-by-side README video of one new-position scene: with the V-JEPA 2 probe servo (the 23/50 method) and
# without it (control: SmolVLA + the same fixed grab). Usage: bash scripts/run_video.sh 100085 1080  (1080 per side -> 3840 px wide)
cd "$(dirname "$0")/.."
S=${1:-100085}; RES=${2:-1080}
E="--model-dir outputs/smolvla_baseline/final --world-model outputs/world_model4 --variant position --episodes 1 --seeds $S --videos --video-height $RES"
nice -n 19 ionice -c 3 .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/stage3_eval.py $E \
  --refine-steps 0 --servo-steps 15 --servo-max-dist 15 --stop-at 2 --probe-best --tag video_probe
nice -n 19 ionice -c 3 .venv/bin/python src/thermal_guard.py -- .venv/bin/python src/stage3_eval.py $E \
  --refine-steps 0 --tag video_control
.venv/bin/python src/make_side_by_side.py --seed $S --height $RES
echo "== done $(date)"
