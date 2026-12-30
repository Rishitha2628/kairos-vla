"""Side-by-side video of one new-position scene: without V-JEPA 2 (left) and with it (right).

    ~/kairos/.venv/bin/python ~/kairos/src/make_side_by_side.py --seed 100085

Reads the episode videos recorded by scripts/run_video.sh (stage3_eval.py --videos, 1080p):
  left   outputs/eval/video_control/...   SmolVLA + the same fixed grab, no V-JEPA 2
  right  outputs/eval/video_probe/...     SmolVLA + V-JEPA 2 probe servo
Each frame is cropped to the robot and pot, given a little contrast (the sim's white table washes out), and labelled
with a translucent box; each side gets a result badge when its episode ends. Writes results/media/side_by_side_seed<N>.mp4
(full resolution, H.264) and a .gif for the README. Both clips play in step (one frame per action).
"""
import argparse
import json
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

KAIROS = Path(__file__).resolve().parent.parent  # repo root (this file is in src/)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
GREEN, RED = (46, 160, 67), (200, 55, 55)
GAP = 12  # px between the panels


class Clip:
    """Frames read one at a time (1080p clips do not fit in memory); past the end, the last frame repeats."""

    def __init__(self, path, box, lut):
        self.n = imageio.get_reader(path).count_frames()
        self.it, self.last, self.box, self.lut = iter(imageio.get_reader(path)), None, box, lut

    def __len__(self):
        return self.n

    def next(self):
        f = next(self.it, None)
        if f is not None:
            x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(self.box, f.shape[1::-1] * 2))
            self.last = self.lut[f[y0:y1, x0:x1]]
        return self.last


def label(img, title, sub, scale):
    """Translucent rounded box, top left, with a bold title and a smaller subtitle."""
    d = ImageDraw.Draw(img, "RGBA")
    ft, fs = ImageFont.truetype(FONT.format("-Bold"), int(30 * scale)), ImageFont.truetype(FONT.format(""), int(19 * scale))
    pad, x, y = int(14 * scale), int(20 * scale), int(18 * scale)
    w = max(d.textlength(title, font=ft), d.textlength(sub, font=fs)) + 2 * pad
    h = int(30 * scale) + int(19 * scale) + int(10 * scale) + 2 * pad
    d.rounded_rectangle([x, y, x + w, y + h], radius=int(10 * scale), fill=(25, 25, 28, 200))
    d.text((x + pad, y + pad - int(3 * scale)), title, font=ft, fill="white")
    d.text((x + pad, y + pad + int(38 * scale)), sub, font=fs, fill=(215, 215, 220))


def badge(img, ok, text, scale):
    """Result pill, top right (kept short so it clears the label box)."""
    d = ImageDraw.Draw(img, "RGBA")
    f = ImageFont.truetype(FONT.format("-Bold"), int(30 * scale))
    pad = int(18 * scale)
    w, h = d.textlength(text, font=f) + 2 * pad, int(30 * scale) + 2 * pad
    x, y = img.width - w - int(20 * scale), int(18 * scale)
    d.rounded_rectangle([x, y, x + w, y + h], radius=h / 2, fill=(*(GREEN if ok else RED), 235))
    d.text((x + pad, y + pad - int(4 * scale)), text, font=f, fill="white")


def episode(tag, seed):
    eps = json.loads((KAIROS / "outputs" / "eval" / tag / "lift_pot_position.json").read_text())["episodes"]
    return next(e for e in eps if e["seed"] == seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--crop", type=float, nargs=4, default=[0.17, 0.09, 0.83, 0.84],
                   help="x0 y0 x1 y1 as fractions of the frame: the robot and pot")
    p.add_argument("--contrast", type=float, default=1.12)
    p.add_argument("--tail", type=int, default=30, help="frames held after the V-JEPA 2 run succeeds")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--gif-width", type=int, default=1274)
    p.add_argument("--text-scale", type=float, default=1.8,
                   help="label size multiplier, so the labels stay readable in the downscaled README gif")
    a = p.parse_args()
    x = np.arange(256) / 255.0
    lut = (255 * np.clip(0.5 + a.contrast * (x ** 1.08 - 0.5), 0, 1)).astype(np.uint8)  # darker mids, more contrast
    left_ep, right_ep = episode("video_control", a.seed), episode("video_probe", a.seed)
    left, right = Clip(left_ep["video"], a.crop, lut), Clip(right_ep["video"], a.crop, lut)
    n = len(right) + a.tail if right_ep["success"] else max(len(left), len(right)) + a.tail
    out_dir = KAIROS / "results" / "media"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4, gif = out_dir / f"side_by_side_seed{a.seed}.mp4", out_dir / f"side_by_side_seed{a.seed}.gif"
    writer = None
    for i in range(n):
        panels = []
        for clip, ep, title, sub in ((left, left_ep, "Without V-JEPA 2", "SmolVLA alone, unseen pot position"),
                                     (right, right_ep, "With V-JEPA 2", "SmolVLA + V-JEPA 2 guides the hands")):
            img = Image.fromarray(clip.next())
            scale = img.height / 810 * a.text_scale
            label(img, title, sub, scale)
            # badge once this episode ends; the control also shows its (final) result when the V-JEPA 2 run is done
            if i >= len(clip) - 1 or (right_ep["success"] and i >= len(right) - 1):
                badge(img, ep["success"], "Pot lifted" if ep["success"] else "Not lifted", scale)
            panels.append(np.asarray(img))
        h = panels[0].shape[0]
        row = np.concatenate([panels[0], np.full((h, GAP, 3), 255, np.uint8), panels[1]], 1)
        row = row[: row.shape[0] // 2 * 2, : row.shape[1] // 2 * 2]  # even size for H.264
        if writer is None:
            writer = imageio.get_writer(mp4, fps=a.fps, codec="libx264", macro_block_size=1,
                                        ffmpeg_params=["-crf", "16", "-preset", "slow"])
        writer.append_data(row)
    writer.close()
    # no dithering: keeps the grey sim surfaces smooth and the gif under GitHub's 10 MB
    vf = (f"fps=8,scale={a.gif_width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
          f"[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, "-loop", "0", str(gif)], check=True)
    print(f"{mp4} {row.shape[1]}x{row.shape[0]} ({mp4.stat().st_size / 2**20:.1f} MB), {gif} "
          f"({gif.stat().st_size / 2**20:.1f} MB); left {left_ep['success']}, right {right_ep['success']}")


if __name__ == "__main__":
    main()
