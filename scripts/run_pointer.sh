#!/bin/bash
# Step 3b: the general helper with a real pointer (no training, no simulator labels). Run after
# run_camera_helper.sh (the perfect-pointer upper bound) has finished.
#   1. first frames + depth: 300 new-position scenes (pointer accuracy) and the 50 official test scenes
#   2. each pointer on both (pointer.py): accuracy on the 300, saved picks for the 50
#   3. the robot test on the 50 scenes with each pointer's picks (same settings as the perfect-pointer run)
set -e
cd "$(dirname "$0")/.."
N="nice -n 19 ionice -c 3"
T=".venv/bin/python src/thermal_guard.py --"
$N $T .venv/bin/python src/probe_record.py --variant position --n 300 --seed-start 830000 --out frames_pointer_position.npz
$N $T .venv/bin/python src/probe_record.py --variant position --test 50 --seed-start 100000 --out frames_test_position.npz
for B in gdino qwen; do
  $N $T .venv-train/bin/python src/pointer.py --backend $B --frames outputs/probe_where/frames_pointer_position.npz --name ${B}_accuracy.json
  $N $T .venv-train/bin/python src/pointer.py --backend $B --frames outputs/probe_where/frames_test_position.npz
done
for B in gdino qwen; do
  $N $T .venv/bin/python src/stage3_eval.py --model-dir outputs/smolvla_baseline/final --variant position \
    --episodes 50 --refine-steps 0 --servo-steps 25 --servo-max-dist 40 --stop-at 2 --probe-best --standoff 4 \
    --settle 2 --target camera --pointer $B \
    --tag smolvla_baseline_smooth_ns1_reach0_stop2_servo25_pbest_standoff4_settle2_maxd40_cam$B
done
echo "== done $(date)"
