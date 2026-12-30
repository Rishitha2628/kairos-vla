"""Probe labels from the robot's own experience, no simulator ground truth.

In an episode that lifted the pot, each hand's TCP at the moment its gripper closed (forward kinematics of the
recorded joint angles) is where that hand holds its handle. Every earlier frame since that hand's previous grasp
attempt gets the label "handle = that point, seen from the hand's current TCP frame", again from forward kinematics.
Only the episode outcome (pot lifted or not) and the robot's joint angles are used: both are available on a real robot.

    ~/kairos/.venv/bin/python ~/kairos/src/self_label.py            # label all practice episodes
    ~/kairos/.venv/bin/python ~/kairos/src/self_label.py --check    # compare with the sim labels where they exist

Output: outputs/self_labels/<source>/seed<N>.npz with dist (T+1, 2) m and offset (T+1, 2, 3) m, NaN where unlabelled.
The simulator is only used once, to build the robot's kinematic model (pinocchio).
"""
import argparse
import glob
from pathlib import Path

import numpy as np

import stage3_eval as se

KAIROS = se.KAIROS
SOURCES = ("rollouts", "play", "near")


def closings(g, thr=0.45):
    """frame indices where a gripper command goes from open (>= thr) to closing (< thr)."""
    return [f for f in range(1, len(g)) if g[f] < thr <= g[f - 1]]


def label_episode(kin, state, window=None):
    T = len(state)
    dist, offset = np.full((T, 2), np.nan, np.float32), np.full((T, 2, 3), np.nan, np.float32)
    for k in range(2):
        c = closings(state[:, se.GRIP[k]])
        if not c:
            continue
        g, start = c[-1], (c[-2] if len(c) > 1 else 0)  # the grasp that lifted the pot, and the previous attempt
        a = kin.arms[k]
        q = a["ent"].get_qpos().astype(np.float64)

        def tcp(f):
            q[a["idx"]] = state[f, se.ARMS[k]]
            return kin.tcp(k, q)

        handle, _ = tcp(g)
        if window:  # only the final approach: earlier, the hands may have pushed the pot since
            start = max(start, g - window)
        for f in range(start, g + 1):
            p, rot = tcp(f)
            offset[f, k] = rot.T @ (handle - p)
            dist[f, k] = np.linalg.norm(handle - p)
    return dist, offset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=60, help="label only this many frames before each grasp")
    p.add_argument("--check", action="store_true", help="compare with the simulator's labels (near data)")
    a = p.parse_args()
    ev = se.ev
    ev.base.TASK = "lift_pot"
    args_env = ev.base.load_args()
    env = getattr(ev.importlib.import_module("envs.lift_pot"), "lift_pot")()
    env.setup_demo(now_ep_num=0, seed=100000, is_test=True, **args_env)  # only to build the robot model
    kin = se.Kin(env.robot)
    total = {}
    errs = []
    for src in SOURCES:
        out = KAIROS / "outputs" / "self_labels" / src
        out.mkdir(parents=True, exist_ok=True)
        n_ok = n_rows = 0
        for path in sorted(glob.glob(str(KAIROS / "outputs" / src / "lift_pot" / "seed*" / "meta.npz"))):
            meta = np.load(path)
            T = len(meta["state"])
            dist, offset = np.full((T, 2), np.nan, np.float32), np.full((T, 2, 3), np.nan, np.float32)
            if meta["success"]:  # only the outcome decides whether the episode gives labels
                dist, offset = label_episode(kin, meta["state"].astype(np.float64), a.window)
                n_ok += 1
                n_rows += int((~np.isnan(dist)).sum())
                if a.check and "offset" in meta.files:
                    m = ~np.isnan(dist) & (meta["phase"][:, None] < 2)
                    errs.append(np.linalg.norm(offset[m] - meta["offset"][m], axis=-1))
            np.savez_compressed(out / f"seed{int(meta['seed'])}.npz", dist=dist, offset=offset)
        total[src] = (n_ok, n_rows)
        print(f"{src}: {n_ok} successful episodes -> {n_rows} labelled (frame, hand) pairs", flush=True)
    if errs:
        e = 100 * np.concatenate(errs)
        print(f"check vs simulator labels (near, before closing): {len(e)} pairs, mean {e.mean():.2f} cm, "
              f"median {np.median(e):.2f} cm, 90th pct {np.percentile(e, 90):.2f} cm")
    env.close_env()


if __name__ == "__main__":
    main()
