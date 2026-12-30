#!/bin/bash
# Fine-tune SmolVLA on its own probe-guided successes at new pot positions, vs the same amount of scripted-expert
# data there (the ceiling). Both start from the baseline, keep the original 100 demos in, and are tested alone
# (no probe, no servo) on the same 50 unseen-position scenes as the 2/50 baseline. New data: seeds 700000+.
#   1. self    stage3_eval.py --record: the 38/50 controller (SmolVLA + V-JEPA 2 probe servo, line up first) on
#              140 scenes, every scene tried (--no-expert-check); successes are recorded
#   2. build the dataset (original demos + N self episodes), fine-tune, evaluate SmolVLA alone at new and demo positions
#   3. expert  collect_expert.py: N scripted-expert successes, then the same build / fine-tune / evaluate
# N = the number of self-collected successes (at most 100), so both fine-tuning sets get the same amount of new data.
# Every step resumes where it stopped; the script stops on a heat kill or repeated crashes (rerun it to continue).
set -e
cd "$(dirname "$0")/.."
STEPS=6000       # fine-tuning steps (batch 8); the baseline had 20000 from smolvla_base
G="nice -n 19 ionice -c 3 .venv/bin/python src/auto_resume.py"
# Loading the policy server (SmolVLA + the 5.3 GB V-JEPA 2 checkpoint) with RAM nearly full froze the laptop
# (2026-12-10, no swap): wait for enough free RAM before every heavy step.
wait_mem() {
  until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 8 ]; do
    echo "$(date '+%F %T') waiting for 8 GB free RAM (close some Chrome tabs)"; sleep 60
  done
}
T=".venv/bin/python src/thermal_guard.py --"

wait_mem
$G --done data/finetune_raw/self/.done -- $T .venv/bin/python src/stage3_eval.py \
  --model-dir outputs/smolvla_baseline/final --world-model outputs/world_model4 --variant position --episodes 140 \
  --refine-steps 0 --servo-steps 25 --servo-max-dist 15 --stop-at 2 --probe-best --standoff 4 --settle 2 \
  --seed-start 700000 --no-expert-check --record data/finetune_raw/self --tag collect_self_700000
touch data/finetune_raw/self/.done
N=$(ls -d data/finetune_raw/self/seed* | wc -l)
N=$(( N < 100 ? N : 100 ))
echo "new episodes per fine-tuning set: $N"

finetune() {  # $1 = self | expert
  if [ ! -f data/finetune_$1/meta/instructions.json ]; then
    nice -n 19 ionice -c 3 .venv-train/bin/python src/build_finetune_dataset.py \
      --extra data/finetune_raw/$1 --max-extra $N --root data/finetune_$1
  fi
  wait_mem
  $G --done outputs/smolvla_ft_$1/final --on-restart=--resume -- $T .venv-train/bin/python src/train_smolvla.py \
    --dataset-root data/finetune_$1 --output-dir outputs/smolvla_ft_$1 --base outputs/smolvla_baseline/final \
    --steps $STEPS --lr 5e-5 --warmup 200 --save-every 500
  for V in position standard; do
    wait_mem
    $G --done outputs/eval/.never -- $T .venv/bin/python src/step4_eval.py \
      --model-dir outputs/smolvla_ft_$1/final --task lift_pot --variant $V --episodes 50 --smooth --noise-seed 1
  done
}

finetune self

wait_mem
$G --done data/finetune_raw/expert/.done -- $T .venv/bin/python src/collect_expert.py \
  --variant position --seed-start 700000 --episodes $N --out data/finetune_raw/expert
touch data/finetune_raw/expert/.done
finetune expert
echo "== done $(date)"
