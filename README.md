# kairos-vla

**Can a world model make a small VLA better, instead of switching to a bigger one?**

Large VLAs such as π0.5 (~3B parameters, trained on far more robot data) generalise better than small ones,
but they need far more GPU memory to fine-tune and run. [SmolVLA](https://huggingface.co/lerobot/smolvla_base) (~450M) fits on a laptop
but is weaker, especially away from its training demos. This project keeps SmolVLA frozen and adds
[V-JEPA 2](https://github.com/facebookresearch/vjepa2) at test time: V-JEPA 2 features of the wrist cameras
tell where each handle is relative to the hand, and the hands are steered there before SmolVLA grasps and lifts.
No new expert demos, no retraining of the VLA.

Task: bimanual `lift_pot` in [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin). Everything runs on one
laptop (RTX 3060 6 GB), which is the setting where a small VLA is the only option.

## Main result

SmolVLA, trained on 50 demos, lifts the pot 71% of the time at the demo positions but only **4%** when the
pot is placed somewhere new. Adding a V-JEPA 2 hand-to-handle probe, trained on practice runs
(no expert demos at the new positions, SmolVLA not retrained), raises that to **46%**:

| Unseen pot positions, same 50 scenes | Success |
|---|---|
| SmolVLA alone | 2 (4%) |
| Control: same grasp, no V-JEPA 2 | 0 (0%) |
| SmolVLA + world-model reach planner (first version) | 6 (12%) |
| **SmolVLA + V-JEPA 2 probe servo** | **23 (46%)** |
| Upper bound: servo with the simulator's true handle positions (diagnostic) | 27 (54%) |

![Same unseen pot position: SmolVLA alone fails, SmolVLA + V-JEPA 2 lifts the pot](results/media/side_by_side_seed100085.gif)

*Scene 100085, a pot position outside the demos. Left: SmolVLA with the same grab misses the handles and
times out. Right: the V-JEPA 2 probe steers both hands onto the handles and the pot is lifted.*

- The probe gets close to the upper bound: with perfect hand-to-handle information only 4 more scenes succeed.
- When both hands get within 3 cm, the pot is lifted 18 of 21 times. Of the 27 failures, 23 are reach
  failures: moving straight at the handle, an open gripper often bumps the pot and pushes it away (sometimes
  off the table), even with perfect handle positions. 4 are a hand slipping off during the lift.

## How it works

1. **Practice data.** SmolVLA attempts with the pot placed anywhere and random arm drifts near the handles
   (seeds 200000+, separate from the 100000+ test scenes). No expert.
2. **V-JEPA 2 features** of each wrist camera (8×8 grid, PCA to 192 dims).
3. **Probe.** A small network on those features predicts where the handle is relative to the hand
   (distance and direction, in the hand's frame); labels come from the simulator during practice runs.
   Held-out error 1.35 cm, direction cosine 0.95.
4. **Servo.** When SmolVLA is about to grasp, each hand moves up to 15 small steps (≤ 1.5 cm) toward where the
   probe says its handle is, turned into joint moves with the robot's own kinematic model; it stops at 2 cm.
   Afterwards each arm returns to the pose the probe rated closest. Then the grippers close and SmolVLA lifts.

The first version used a V-JEPA 2 world model (features + actions → future features) with a CEM search over
imagined arm corrections. It reached 6/50: the search often moved hands *away* from the handles because it
exploits the world model's errors. Replacing it with the probe's direct estimate gave the jump to 23/50.

## Next steps

- Approach each handle from above (a point over it, then down) so the gripper does not push the pot.
- Only lift once both hands are at their handles; lifting with one hand tilts the pot.
- Turn the gripper to match the handle (pots are rotated up to ±45°) to reduce slipping.

## What did not work

| Idea | Result |
|---|---|
| V-JEPA 2 foresight as an auxiliary training loss | 107 vs 108 of 150, no effect |
| World model picks the best of 8 SmolVLA plans | 112 of 150 vs 107–112 baseline, no gain |
| Same, with 20 varied candidates | 86 of 150, **worse**: the planner exploits the world model's errors |
| CEM reach planner, 24 corrections instead of 8 | 5 of 50: hands drift away again |
| SmolVLA grasps itself after the corrections | 4 of 50: it pulls the hands back off |
| CEM corrections followed by the probe servo | 7 of 50: the CEM step undoes the servo's gains |
| Probe servo + reopen and retry after a missed grab | 23 of 50, no change |
| Probe servo + scripted straight lift instead of SmolVLA's | 19 of 50, worse |

<details>
<summary>Evaluation details</summary>

RoboTwin's protocol: seeds from 100000, only seeds the scripted expert can solve, 400-action limit,
25 of each 50-action chunk executed, smoothed chunks. Pot placements: **standard** = the demos' range
(±5 cm, ±22.5°); **position** = outside it (up to ±10 cm, ±45°). 50 scenes is small, but 23 vs 2 and 23 vs 6 are far outside noise. Per-episode results are in `results/eval/`.

</details>

## Repository

```
src/        Python code (sim, SmolVLA, world models, planners, evaluation)
scripts/    run_*.sh: the exact commands behind each experiment
setup/      demo download, model download, requirements
results/    per-episode eval results, world-model test results, RoboTwin patch
```

| Code in `src/` | Role |
|---|---|
| `step1_*` … `step5_*` | sim check, demo replay, LeRobot conversion, evaluation, V-JEPA 2 encoding |
| `train_smolvla.py`, `foresight.py` | SmolVLA training (+ optional foresight head) |
| `policy_server.py`, `policy_link.py` | SmolVLA / world model served over a socket to the sim |
| `world_model.py`, `train_world_model*.py` | world models and their tests |
| `collect_rollouts.py`, `encode_rollouts.py` | play data and its V-JEPA 2 features |
| `planner.py` | plan picker, reach planner, probe |
| `stage0_*.py`, `stage3_eval.py` | goal-signal test, reach-planner / probe-servo evaluation |
| `thermal_guard.py`, `auto_resume.py` | pause when the laptop runs hot, restart after crashes |

## Setup

- `.venv` (Python 3.10): RoboTwin + sapien, `setup/robotwin_requirements.txt`. Runs the sim.
- `.venv-train` (Python 3.12): LeRobot at commit `fdbfc01`. Trains and serves SmolVLA and V-JEPA 2.
- RoboTwin at `RoboTwin/` (commit `ea8b211`) with `results/patches/robotwin_curobo_placeholder.patch`.
- Demos: `bash setup/get_demos.sh`; V-JEPA 2 ViT-g weights: `python setup/download_models.py`.

```bash
.venv-train/bin/python src/train_smolvla.py
.venv/bin/python src/step4_eval.py --model-dir outputs/smolvla_baseline/final --task lift_pot --variant position --smooth
bash scripts/run_servo_only.sh      # probe servo at new positions (23/50)
bash scripts/run_video.sh 100085    # side-by-side video
```
