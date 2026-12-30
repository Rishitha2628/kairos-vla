# kairos-vla

![Same unseen pot position: SmolVLA alone fails, SmolVLA + V-JEPA 2 lifts the pot](results/media/side_by_side_seed100085.gif)

*Scene 100085, a pot position outside the demos. Left: SmolVLA with the same grab misses the handles and
times out. Right: the V-JEPA 2 probe steers both hands onto the handles and the pot is lifted (recorded with the
first-version servo).*

**Can frozen V-JEPA 2 features make a small VLA work where its demos never went, instead of switching to a bigger VLA?**

> **Result: at pot positions outside its demos, SmolVLA's success on `lift_pot` rises from 4% to 76% (2/50 → 38/50)**
> with a frozen V-JEPA 2 wrist-camera probe driving a line-up-first servo, trained only on the robot's own practice
> runs (no expert demos, SmolVLA not retrained). Fine-tuning SmolVLA on its own probe-guided successes then lifts
> the policy alone from 4% to 22% (40% with the same number of expert demos).

Large VLAs such as π0.5 (~3B parameters, trained on far more robot data) generalise better than small ones,
but they need far more GPU memory to fine-tune and run. [SmolVLA](https://huggingface.co/lerobot/smolvla_base) (~450M) fits on a laptop
but is weaker, especially away from its training demos. This project keeps SmolVLA frozen and adds
[V-JEPA 2](https://github.com/facebookresearch/vjepa2) at test time: V-JEPA 2 features of the wrist cameras
tell where each handle is relative to the hand, and the hands are steered there before SmolVLA grasps and lifts.
No new expert demos, no retraining of the VLA. (A learned V-JEPA 2 *world model* with planning was tried first and
reached only 6/50; it is not part of the final method.)

Task: bimanual `lift_pot` in [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin). Everything runs on one
laptop (RTX 3060 6 GB), which is the setting where a small VLA is the only option.

## Main result

SmolVLA, trained on 50 demos, lifts the pot 71% of the time at the demo positions but only **4%** when the
pot is placed somewhere new. Adding a V-JEPA 2 hand-to-handle probe, trained on practice runs
(no expert demos at the new positions, SmolVLA not retrained), raises that to **76% (38/50)** when each hand first
lines up with its handle before moving in (46% for the first version, which moved straight in):

| Pot positions | Method | Success | 95% interval |
|---|---|---|---|
| Demo range (in-distribution), 150 scenes | SmolVLA alone | 107 (71%) | 64–78% |
| **Outside the demo range**, same 50 scenes | SmolVLA alone | 2 (4%) | 1–13% |
| | Control: same grasp, no V-JEPA 2 | 0 (0%) | 0–7% |
| | SmolVLA + world-model reach planner (first version) | 6 (12%) | 6–24% |
| | SmolVLA + V-JEPA 2 probe servo (first version) | 23 (46%) | 33–60% |
| | **+ line up first, then move in** | **38 (76%)** | **63–86%** |
| | Reference: first-version servo with the simulator's true handle positions (diagnostic, not a real method) | 27 (54%) | 40–67% |

Intervals are Wilson 95% intervals; all rows use the same 50 test scenes and the same 400-action limit.

**Caveats.**
- The probe's training labels come from the simulator (see *How it works*). At test time the controller uses only
  camera images and the robot's joint angles.
- "Unseen positions" means unseen in SmolVLA's demos. The probe's practice runs (different seeds) were collected
  over the same wide placement range as the test.
- The reference row is not an upper bound: it used the first-version servo (no line-up step, larger servo range,
  no return-to-best step). With the line-up step, the camera-only probe scores higher than it.
- 76% at new positions is above SmolVLA's own 71% at the demo positions, but the two are different scene sets and
  the line-up servo has not been run at the demo positions, so this does not show it is better there.

**Reading these numbers.** Published `lift_pot` results (RoboTwin 2.0 and policies evaluated on it) are measured
at the standard pot placements the policies were trained on. All the method numbers here are at placements *outside*
the demo range (up to ±10 cm, ±45° instead of ±5 cm, ±22.5°), where the same SmolVLA drops from 71% to 4%. So 46%
and 76% should be compared with SmolVLA's 4% on these scenes, not with in-distribution results.

- The gains over SmolVLA alone (23 and 38 vs 2) are far outside noise. 38 vs 23 is a paired comparison on the same
  scenes: the line-up step won 18 scenes and lost 3.
- Why the line-up step: in the first version, 23 of 27 failures were reach failures. Moving straight at the handle
  while still 5–6 cm off to the side, the open gripper bumps the pot and pushes it away (sometimes off the table),
  even with perfect handle positions. 4 were a hand slipping off during the lift.
- With the line-up step, 7 of the 12 remaining failures lift the pot partly while one hand is off its handle
  (it slipped or never gripped); 5 never lift it (reach misses; once the pot was pushed off the table).

## How it works

1. **Practice data.** SmolVLA attempts with the pot placed anywhere in the wide range and random arm drifts near
   the handles (seeds 200000+, separate from the 100000+ test scenes). No expert.
2. **V-JEPA 2 features** of each wrist camera (8×8 grid, PCA to 192 dims).
3. **Probe.** A small network on those features predicts where the handle is relative to the hand
   (distance and direction, in the hand's frame); labels come from the simulator during practice runs.
   Held-out error 1.35 cm, direction cosine 0.95 (the training epoch was picked on that same held-out set, so this
   is optimistic). On the test scenes themselves, its distance error is about 1–1.2 cm with the hand 3–10 cm away. *Limitation:* simulator labels are not available on a real
   robot. A self-labelled version (labels from the robot's own grasps and forward kinematics,
   `src/self_label.py`) was tried and failed (2 of 24): the pot moves before the grasp, so labels are 3–5 cm off.
4. **Servo.** When SmolVLA is about to grasp, each hand moves up to 15 small steps (≤ 1.5 cm) toward where the
   probe says its handle is, turned into joint moves with the robot's own kinematic model; it stops at 2 cm.
   Afterwards each arm returns to the pose the probe rated closest. Then the grippers close and SmolVLA lifts.
5. **Line up first** (`--standoff 4`). While a hand is more than 1.5 cm off to the side of its handle (probe
   estimate, in the hand's frame), it holds 4 cm short along its approach direction and only corrects sideways;
   once lined up, it moves in. Up to 25 servo moves with 2 settle steps each. This took 23/50 to 38/50.

The first version used a V-JEPA 2 world model (features + actions → future features) with a CEM search over
imagined arm corrections. It reached 6/50: the search often moved hands *away* from the handles because it
exploits the world model's errors. Replacing it with the probe's direct estimate gave the jump to 23/50, and lining
up first gave 38/50. The learned world model is not used in either.

## Fine-tuning SmolVLA on its own successes

The probe servo needs V-JEPA 2 at run time. To move the skill into SmolVLA itself, SmolVLA + probe servo attempted
140 new-position scenes (seeds 700000+, not filtered by the expert) and the 76 successes were recorded
(`--record`). SmolVLA was fine-tuned from the baseline for 6000 steps on these plus the original 100 demos. As the
ceiling, a second copy was fine-tuned on 76 scripted-expert demos at new positions instead (the planner reads the
exact pot pose). Tested **without the probe**, same 50 test scenes each:

| SmolVLA alone | New positions | 95% CI | Demo positions | 95% CI |
|---|---|---|---|---|
| Before fine-tuning | 2 (4%) | 1–13% | 38 (76%) | 63–86% |
| Fine-tuned on own probe-guided successes | **11 (22%)** | 13–35% | 31 (62%) | 48–74% |
| Fine-tuned on scripted-expert demos (ceiling) | 20 (40%) | 28–54% | 34 (68%) | 54–79% |

- Self-practice lifts SmolVLA alone from 2 to 11 at new positions with no human or expert data: about half of the
  gain the expert data gives (18). It costs some accuracy at demo positions (38 → 31); the expert data costs less
  (38 → 34), so part of the drop is from the practice data itself (servo moves are slower and less smooth than the
  demos).
- With the probe still attached, SmolVLA reaches 38/50; fine-tuning keeps about a third of that without it.

## Does SmolVLA know where the pot is?

To find where SmolVLA fails at new positions, linear probes (kernel ridge regression, 5-fold CV) were trained to
read the two handle positions from the first frame of 300 demo-range and 300 new-position scenes, using different
parts of SmolVLA. Median handle error at new positions (5-fold within the new-position scenes; guessing the
centre gives 9.6 cm):

| Read from | Baseline | Fine-tuned (self) | Fine-tuned (expert) |
|---|---|---|---|
| Raw pixels (control) | 3.3 cm | | |
| Frozen vision features | **1.8 cm** | 1.8 cm | 1.8 cm |
| Language-model layers (KV cache, layers 0–15) | 1.8 cm | 1.8 cm | 1.8 cm |
| Predicted actions (action chunk) | **3.9 cm** | 3.8 cm | 3.5 cm |

- SmolVLA's frozen vision features locate the handles to 1.8 cm at unseen positions, but its predicted actions
  carry only 3.9 cm of that: **it sees where the pot is but does not act on it**. The failure is in the action
  expert, not perception.
- Fine-tuning only trains the action expert (the vision-language model is frozen), so the feature rows are
  identical; the action rows improve slightly, most with expert data.
- Trained on demo-range scenes only and tested at new positions, the vision features still reach 4.8 cm (pixels:
  16.7 cm), so the features extrapolate far better than raw images.

Code: `src/probe_record.py`, `src/probe_where.py`, `scripts/run_probe_where.sh`; numbers in
`results/probe_where/results.json`.

## Next steps

- Only lift once both hands are at their handles; lifting with one hand tilts the pot (now the main failure).
- Close the gap to the expert ceiling: smooth the recorded servo moves before training, repeat the loop with the
  fine-tuned model (more and better practice data), and keep the demo-position skill (weight the original demos).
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
| Probe trained on self-labels (forward kinematics at the robot's own grasps) | 2 of 24, stopped: labels 3–5 cm off |

<details>
<summary>Evaluation details</summary>

RoboTwin's protocol: seeds from 100000, only seeds the scripted expert can solve, 400-action limit,
25 of each 50-action chunk executed, smoothed chunks. Pot placements: **standard** = the demos' range
(±5 cm, ±22.5°); **position** = outside it (up to ±10 cm, ±45°). 50 scenes is small, but 38 vs 2, 23 vs 2 and 23 vs 6 are far outside noise. Per-episode results are in `results/eval/`.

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
bash scripts/run_standoff.sh        # + line up first (38/50)
bash scripts/run_finetune.sh        # practice data, fine-tune, test (self 11/50, expert 20/50)
bash scripts/run_probe_where.sh     # does SmolVLA know where the pot is (linear probes)
bash scripts/run_video.sh 100085    # side-by-side video
```
