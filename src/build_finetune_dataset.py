"""Fine-tuning set: the original 100 clean demos + new lift_pot episodes at new pot positions.

    ~/kairos/.venv-train/bin/python ~/kairos/src/build_finetune_dataset.py \
        --extra data/finetune_raw/self --max-extra 150 --root data/finetune_self

The originals (50 lift_pot + 50 beat_block_hammer, as step3_convert_to_lerobot.py) stay in so SmolVLA does not
forget the demo positions or the other task. --extra: dirs of episodes from stage3_eval.py --record (SmolVLA's
own probe-guided successes) or collect_expert.py (scripted expert), one seed<N>/ dir each (3 camera mp4s +
meta.npz); the first --max-extra of them, by seed, are added. Same features, fps and image-stats fix as the
original set, so train_smolvla.py reads it as is.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import av
import h5py
import numpy as np

import step3_convert_to_lerobot as s3
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def read_video(path):
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--extra", type=Path, nargs="+", required=True)
    ap.add_argument("--max-extra", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = args.root if args.root.is_absolute() else s3.KAIROS / args.root
    rng = random.Random(args.seed)
    if root.exists():
        shutil.rmtree(root)
    image = {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channel"]}
    dataset = LeRobotDataset.create(
        repo_id=s3.REPO_ID, fps=s3.FPS, root=root, robot_type="aloha-agilex",
        features={
            **{f"observation.images.{k}": image for k in s3.CAMERAS},
            "observation.state": {"dtype": "float32", "shape": (14,), "names": s3.JOINT_NAMES},
            "action": {"dtype": "float32", "shape": (14,), "names": s3.JOINT_NAMES},
        },
        image_writer_threads=2,
    )
    instructions = []

    def add(state, action, images, instruction, seen, source):
        for t in range(len(action)):
            dataset.add_frame({**{f"observation.images.{k}": images[k][t] for k in s3.CAMERAS},
                               "observation.state": state[t], "action": action[t], "task": instruction})
        dataset.save_episode()
        instructions.append({"episode_index": len(instructions), "source": source,
                             "instruction": instruction, "seen": list(seen)})
        print(f"[{len(instructions):3d}] {source}: {len(action)} frames", flush=True)

    for task in s3.TASKS:  # the original demos, exactly as step3_convert_to_lerobot.py adds them
        src = s3.DEMOS / task / "aloha_agilex"
        for ep in range(50):
            seen = json.loads((src / "instruction" / f"episode_{ep:07d}.json").read_text())["seen"]
            with h5py.File(src / "data" / f"episode_{ep:07d}.hdf5", "r") as f:
                state, action = s3.joints(f, "state"), s3.joints(f, "action")
                images = {k: [s3.decode_image_bit(b) for b in f[f"vision/{v}/colors"][:]] for k, v in s3.CAMERAS.items()}
            add(state, action, images, rng.choice(seen), seen, f"demo {task} ep{ep}")

    files = sorted((p for d in args.extra for p in (d if d.is_absolute() else s3.KAIROS / d).glob("seed*")),
                   key=lambda p: int(p.name[4:]))[:args.max_extra]
    for p in files:
        z = np.load(p / "meta.npz")
        images = {k: read_video(p / f"{k}.mp4") for k in s3.CAMERAS}
        assert all(len(v) == len(z["action"]) for v in images.values()), (p, [len(v) for v in images.values()])
        assert images["cam_high"][0].shape == (240, 320, 3), images["cam_high"][0].shape
        add(z["state"].astype(np.float32), z["action"].astype(np.float32), images, str(z["instruction"]),
            [str(s) for s in z["seen"]], f"{p.parent.name} {p.name}")

    dataset.finalize()
    (root / "meta" / "instructions.json").write_text(json.dumps(instructions, indent=1))
    print(f"\nFinalized {len(instructions)} episodes ({len(files)} new). Recomputing image stats:")
    s3.fix_image_stats(root)
    print(f"Done: {root}")


if __name__ == "__main__":
    main()
