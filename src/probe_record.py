"""Step 1 of the "does SmolVLA know where the pot is?" test: first-frame snapshots with the true pot pose.

    ~/kairos/.venv/bin/python ~/kairos/src/probe_record.py --variant standard --n 300 --seed-start 800000
    ~/kairos/.venv/bin/python ~/kairos/src/probe_record.py --variant position --n 300 --seed-start 810000

For each seed the lift_pot scene is set up (standard = the demo range, position = the training pot at poses the
demos never had, hard_variants.py) and nothing is executed: the 3 policy cameras, the joint state, the
instruction SmolVLA would get, the pot's root pose and both handle points are saved. No expert check: every
scene is kept (we only look at it). Resumable: an existing output with the same seeds is extended.

Output: outputs/probe_where/frames_<variant>.npz with
  cam_high, cam_left_wrist, cam_right_wrist (N, 240, 320, 3) uint8, state (N, 14), seed (N,), instruction (N,),
  pot (N, 7) position + quaternion, handles (N, 2, 3) left/right handle points (world, m),
  depth (N, 240, 320) head-camera depth (m, float16), K (3, 3), ext (3, 4) head camera calibration (fixed),
  oracle_px (N, 2, 2) the perfect pointer's handle pixels (camera_target.oracle_points), for pointer.py
--test N: instead of consecutive seeds, the first N official test scenes (seeds from --seed-start that RoboTwin's
scripted expert solves, from the eval's expert cache: the scenes every model is tested on); --out names the file.
"""
import argparse
import importlib
import random
import time
from pathlib import Path

import numpy as np

import step4_eval as ev
import step1_move_robot as base
import hard_variants
import camera_target as ct
import json
from description.utils.generate_episode_instructions import generate_episode_descriptions

KAIROS = ev.KAIROS
KEYS = ["cam_high", "cam_left_wrist", "cam_right_wrist", "state", "seed", "instruction", "pot", "handles", "depth",
        "oracle_px"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["standard", "position"], required=True)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--test", type=int, default=0, help="the first N official test scenes instead of --n seeds")
    p.add_argument("--out", default=None, help="output file name (default frames_<variant>.npz)")
    a = p.parse_args()
    out = KAIROS / "outputs" / "probe_where" / (a.out or f"frames_{a.variant}.npz")
    seeds = list(range(a.seed_start, a.seed_start + a.n))
    if a.test:
        cache = json.loads((KAIROS / "outputs" / "eval" / "expert_cache" / f"lift_pot_{a.variant}.json").read_text())
        seeds = sorted(int(s) for s, v in cache.items() if v["solvable"] and int(s) >= a.seed_start)[:a.test]
        assert len(seeds) == a.test, f"only {len(seeds)} solvable seeds cached"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {k: [] for k in KEYS}
    if out.exists():
        old = np.load(out)
        if all(k in old for k in KEYS):
            data = {k: list(old[k]) for k in KEYS}
    done = set(int(s) for s in data["seed"])

    base.TASK = "lift_pot"
    args_env = base.load_args()
    env = importlib.import_module("envs.lift_pot").lift_pot()
    hard_variants.apply(env, a.variant)
    info = {"{A}": "060_kitchenpot/base0"}  # both variants use the training pot (model 0)

    t0, idx = time.time(), 0
    calib = None
    for seed in seeds:
        if seed in done:
            continue
        env.setup_demo(now_ep_num=idx, seed=seed, is_test=True, **args_env)
        obs = env.get_obs()
        seen = generate_episode_descriptions("lift_pot", [info], 1, seed=seed)[0]["seen"]
        pose = env.pot.get_pose()
        for k, v in ev.CAMERAS.items():
            data[k].append(obs["observation"][v]["rgb"].astype(np.uint8))
        data["state"].append(np.asarray(obs["joint_action"]["vector"], dtype=np.float32))
        data["seed"].append(seed)
        data["instruction"].append(random.Random(f"{seed}:select").choice(seen) if seen else "lift_pot")
        data["pot"].append(np.concatenate([pose.p, pose.q]).astype(np.float32))
        data["handles"].append(np.array([env.pot.get_contact_point(i)[:3] for i in (0, 1)], dtype=np.float32))
        _, depth, K, ext = ct.head_view(env)
        calib = (K, ext)
        data["depth"].append(depth.astype(np.float16))
        data["oracle_px"].append(np.array([[np.nan, np.nan] if q is None else q for q in ct.oracle_points(env, K, ext)],
                                          dtype=np.float32))
        env.close_env(clear_cache=(idx % 5 == 4))
        idx += 1
        if idx % 25 == 0:
            np.savez(out, K=calib[0], ext=calib[1], **{k: np.array(v) for k, v in data.items()})
            print(f"{a.variant}: {len(data['seed'])} scenes, {(time.time() - t0) / idx:.1f} s each", flush=True)
    if calib is None:  # resumed with nothing new: keep the saved calibration
        calib = (old["K"], old["ext"])
    np.savez(out, K=calib[0], ext=calib[1], **{k: np.array(v) for k, v in data.items()})
    print(f"done: {out} ({len(data['seed'])} scenes)", flush=True)


if __name__ == "__main__":
    main()
