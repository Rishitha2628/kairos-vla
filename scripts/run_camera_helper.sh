#!/bin/bash
# Step 3a: the general helper with a perfect pointer. Handles are located once in the head camera + depth
# (camera_target.py), the servo uses that fixed target and the arm's own joint angles - no wrist probe, no V-JEPA.
# Same 50 new-position test scenes as the 38/50 probe result. The distance limit is raised from 15 to 40 cm
# because the camera target, unlike the probe, is accurate far from the handle.
# Waits until the laptop's other project (SAGE / ROS) has been quiet for 20 minutes, then runs.
set -e
cd "$(dirname "$0")/.."
quiet=0
while [ $quiet -lt 20 ]; do
  if pgrep -f "sage-eval|sage_vla|ros2_control_node|contact_replay" >/dev/null; then quiet=0; else quiet=$((quiet + 1)); fi
  [ $quiet -eq 0 ] && echo "$(date '+%F %T') other project running, waiting"
  sleep 60
done
until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 4 ]; do
  echo "$(date '+%F %T') waiting for 4 GB free RAM"; sleep 60
done
echo "$(date '+%F %T') starting"
G="nice -n 19 ionice -c 3 .venv/bin/python src/auto_resume.py"
T=".venv/bin/python src/thermal_guard.py --"
TAG=smolvla_baseline_smooth_ns1_reach0_stop2_servo25_pbest_standoff4_settle2_maxd40_camoracle
$G --done outputs/eval/$TAG/.done -- $T .venv/bin/python src/stage3_eval.py --model-dir outputs/smolvla_baseline/final --variant position \
  --episodes 50 --refine-steps 0 --servo-steps 25 --servo-max-dist 40 --stop-at 2 --probe-best --standoff 4 \
  --settle 2 --target camera --pointer oracle \
  --tag $TAG
touch outputs/eval/$TAG/.done
echo "== done $(date)"
