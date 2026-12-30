#!/bin/bash
# Reviewer follow-ups:
#  1. probe trained on self-labels (the robot's own successful grasps + forward kinematics, no simulator labels),
#     tested on the same 50 unseen-position scenes;
#  2. the simulator-label probe and the true-offset upper bound on 150 scenes instead of 50 (tighter intervals);
#  3. the probe servo at the demo positions (in-distribution), for comparison with SmolVLA's 71%.
cd "$(dirname "$0")/.."
G="nice -n 19 ionice -c 3 .venv/bin/python src/thermal_guard.py --"
EV="--model-dir outputs/smolvla_baseline/final --refine-steps 0 --servo-steps 15 --servo-max-dist 15 --stop-at 2"
echo "== self-label $(date)"
$G .venv/bin/python src/self_label.py --window 60 || exit 1
echo "== train self-label probe $(date)"
$G .venv-train/bin/python src/train_world_model4.py --self-labels --probe-only --out outputs/world_model4_self || exit 1
echo "== eval self-label probe $(date)"
$G .venv/bin/python src/stage3_eval.py $EV --probe-best --variant position --episodes 50 --world-model outputs/world_model4_self \
  --tag smolvla_baseline_smooth_ns1_reach0_stop2_servo15_pbest_SELFPROBE
echo "== 150 scenes $(date)"
$G .venv/bin/python src/stage3_eval.py $EV --probe-best --variant position --episodes 150 --world-model outputs/world_model4
$G .venv/bin/python src/stage3_eval.py $EV --oracle --servo-max-dist 100 --variant position --episodes 150 --world-model outputs/world_model4
echo "== in-distribution $(date)"
$G .venv/bin/python src/stage3_eval.py $EV --probe-best --variant standard --episodes 50 --world-model outputs/world_model4
echo "== done $(date)"
