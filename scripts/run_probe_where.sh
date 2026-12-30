#!/bin/bash
# Step 1 of the plan: does SmolVLA "know" where the pot is? First-frame snapshots of 300 demo-range and 300
# new-position scenes with the true pot pose (probe_record.py), then linear probes on each model's own features
# and actions (probe_where.py). Light: no robot motion, no rollouts. Results: outputs/probe_where/results.json
set -e
cd "$(dirname "$0")/.."
T=".venv/bin/python src/thermal_guard.py --"
N="nice -n 19 ionice -c 3"
wait_mem() {
  until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 3 ]; do
    echo "$(date '+%F %T') waiting for 3 GB free RAM"; sleep 60
  done
}
wait_mem; $N $T .venv/bin/python src/probe_record.py --variant standard --n 300 --seed-start 800000
wait_mem; $N $T .venv/bin/python src/probe_record.py --variant position --n 300 --seed-start 810000
wait_mem; $N $T .venv-train/bin/python src/probe_where.py \
  --models outputs/smolvla_baseline/final outputs/smolvla_ft_self/final outputs/smolvla_ft_expert/final
echo "== done $(date)"
