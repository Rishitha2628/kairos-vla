"""Side-by-side video of one new-position scene: without the world model (left) and with it (right).

    ~/kairos/.venv/bin/python ~/kairos/src/make_side_by_side.py --seed 100072

Reads the episode videos recorded by scripts/run_video.sh (stage3_eval.py --videos):
  left   outputs/eval/video_control/videos/lift_pot_position_seed<N>_*.mp4   same grab, no world model
  right  outputs/eval/video_probe/videos/lift_pot_position_seed<N>_*.mp4        V-JEPA 2 probe servo
and writes results/media/side_by_side_seed<N>.mp4 and a smaller .gif (for the README). Both clips play in step (one
frame per action); the video stops shortly after the right one finishes, with each side's final result shown.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

KAIROS = Path(__file__).resolve().parent.parent  # repo root (this file is in src/)
W, H, BAR = 640, 360, 56
GREEN, RED, GREY = (40, 140, 60), (170, 40, 40), (40, 40, 40)


def read(path):
    return [cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in imageio.mimread(path, memtest=False)]


def text(img, s, xy, scale, thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)


def panel(frame, title, sub, result=None):
    out = np.zeros((H + BAR, W, 3), np.uint8)
    out[:BAR] = GREY
    text(out, title, (12, 24), 0.62, 2)
    text(out, sub, (12, 46), 0.45)
    out[BAR:] = frame
    if result is not None:  # final banner over the frozen last frame
        ok, label = result
        y0 = BAR + H - 58
        out[y0:BAR + H] = (out[y0:BAR + H] * 0.25 + np.array(GREEN if ok else RED) * 0.75).astype(np.uint8)
        text(out, label, (14, BAR + H - 20), 0.8, 2)
    return out


def result(ep, ended):
    if not ended:
        return None
    return (True, "pot lifted: success") if ep["success"] else (False, "not lifted (400-step limit)")


def episode(tag, seed):
    eps = json.loads((KAIROS / "outputs" / "eval" / tag / "lift_pot_position.json").read_text())["episodes"]
    return next(e for e in eps if e["seed"] == seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tail", type=int, default=30, help="frames shown after the world-model run ends")
    p.add_argument("--fps", type=int, default=15)
    a = p.parse_args()
    left_ep, right_ep = episode("video_control", a.seed), episode("video_probe", a.seed)
    left, right = read(left_ep["video"]), read(right_ep["video"])
    n = min(max(len(left), len(right)), len(right) + a.tail) if right_ep['success'] else max(len(left), len(right)) + a.tail
    out_dir = KAIROS / "results" / "media"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"side_by_side_seed{a.seed}.mp4"
    writer = imageio.get_writer(mp4, fps=a.fps, quality=7, macro_block_size=8)
    for i in range(n):
        lf = left[min(i, len(left) - 1)]
        rf = right[min(i, len(right) - 1)]
        l_res, r_res = (result(left_ep, i >= len(left) - 1 or (right_ep["success"] and i >= len(right))), result(right_ep, i >= len(right) - 1))
        row = np.concatenate([
            panel(lf, "Without V-JEPA 2", "SmolVLA alone (same grab)", l_res),
            np.full((H + BAR, 6, 3), 255, np.uint8),
            panel(rf, "With V-JEPA 2", "SmolVLA + V-JEPA 2 probe guides the hands", r_res)], 1)
        writer.append_data(row)
    writer.close()
    gif = mp4.with_suffix(".gif")
    vf = "setpts=0.5*PTS,fps=12,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, "-loop", "0", str(gif)], check=True)
    print(f"{mp4} ({mp4.stat().st_size / 2**20:.1f} MB), {gif} ({gif.stat().st_size / 2**20:.1f} MB); "
          f"left {left_ep['success']}, right {right_ep['success']}")


if __name__ == "__main__":
    main()
