"""General pointer for the camera helper: finds the pot's two handles in the head image from a text query alone.

    ~/kairos/.venv-train/bin/python ~/kairos/src/pointer.py --backend gdino --variant position
    ~/kairos/.venv-train/bin/python ~/kairos/src/pointer.py --backend qwen --variant position --device cpu

No training and no simulator labels: off-the-shelf models that were already in the Hugging Face cache.
  gdino  Grounding DINO (base): open-vocabulary boxes for "pot handle."; the 2 best non-overlapping boxes; inside
         each box the handle pixel is the foreground pixel (clearly nearer than the box's background, from the
         depth image) closest to the box centre
  qwen   Qwen3-VL-2B-Instruct asked to point at the left and right handles (JSON points, 0-1000 coordinates)
Left/right: the point further left in the image is the robot's left handle (the head camera looks from behind the
robot).

The handles are located once per attempt, on the first frame, before anything moves, and a test scene is fully
determined by its seed, so the pointer runs ahead of time on probe_record.py's first frames and stage3_eval.py
--target camera --pointer <backend> reads the saved pixels (the same result as running it live, without sharing
the 6 GB GPU with SmolVLA and the renderer).

Input: outputs/probe_where/frames_<variant>.npz (probe_record.py; with depth, K, ext, oracle_px saved).
Output: outputs/pointer/<backend>_<variant>.json {seed: [[u, v] left, [u, v] right] (null where not found)} and,
when the true handle points are in the input, the 3-D error of the lifted points (printed + "_eval" entry).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

KAIROS = Path(__file__).resolve().parent.parent
QUERY = "pot handle."
PROMPT = ("Point to the two handles of the pot: the left handle and the right handle. Answer only with JSON: "
          '[{"point_2d": [x, y], "label": "left handle"}, {"point_2d": [x, y], "label": "right handle"}]')


def foreground_pixel(box, depth, margin=0.01):
    """inside the box: the pixel nearest the box centre among those clearly nearer than the box's background"""
    h, w = depth.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)
    win = depth[y0:y1 + 1, x0:x1 + 1]
    if win.size == 0 or not (win > 0).any():
        return None
    far = np.percentile(win[win > 0], 90)
    vs, us = np.nonzero((win > 0) & (win < far - margin))
    if len(us) == 0:
        return [(x0 + x1) / 2, (y0 + y1) / 2]
    cu, cv = (x1 - x0) / 2, (y1 - y0) / 2
    j = np.argmin((us - cu) ** 2 + (vs - cv) ** 2)
    return [float(x0 + us[j]), float(y0 + vs[j])]


class GDino:
    def __init__(self, device, name="IDEA-Research/grounding-dino-base"):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(device).eval()
        self.device = device

    def __call__(self, rgb, depth):
        img = Image.fromarray(rgb)
        inputs = self.proc(images=img, text=QUERY, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model(**inputs)
        r = self.proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=0.15, text_threshold=0.15, target_sizes=[img.size[::-1]])[0]
        boxes, scores = r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()
        keep = []
        for i in np.argsort(-scores):  # the 2 best boxes that do not overlap much (no duplicates)
            if all(iou(boxes[i], boxes[j]) < 0.3 for j in keep):
                keep.append(i)
            if len(keep) == 2:
                break
        pts = [foreground_pixel(boxes[i], depth) for i in keep]
        return order([p for p in pts if p is not None]), {"boxes": boxes[keep].round(1).tolist(),
                                                          "scores": scores[keep].round(3).tolist()}


class Qwen:
    def __init__(self, device, name="Qwen/Qwen3-VL-2B-Instruct"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(name)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
        self.device = device

    def __call__(self, rgb, depth):
        h, w = rgb.shape[:2]
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(rgb)},
                                             {"type": "text", "text": PROMPT}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to(self.device)
        with torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
        text = self.proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        pts = {}
        for m in re.finditer(r'"point_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\][^}]*?"label"\s*:\s*"([^"]+)"', text):
            x, y = float(m.group(1)) / 1000 * w, float(m.group(2)) / 1000 * h  # Qwen3-VL: relative 0-1000
            pts["left" if "left" in m.group(3).lower() else "right"] = [x, y]
        if len(pts) == 2:  # trust its labels only if they agree with the image layout
            out = [pts["left"], pts["right"]]
        else:
            out = order(list(pts.values()))
        return out, {"text": text}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def order(pts):
    """[left, right] by image x; a single point goes to the side of the image it is on"""
    pts = sorted(pts, key=lambda p: p[0])
    if len(pts) >= 2:
        return [pts[0], pts[-1]]
    if len(pts) == 1:
        return [pts[0], None] if pts[0][0] < 160 else [None, pts[0]]
    return [None, None]


def lift(uv, depth, K, ext):
    u, v = int(round(uv[0])), int(round(uv[1]))
    h, w = depth.shape
    if not (0 <= u < w and 0 <= v < h) or depth[v, u] <= 0:
        return None
    pc = depth[v, u] * np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    return ext[:, :3].T @ (pc - ext[:, 3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gdino", "qwen"], required=True)
    ap.add_argument("--variant", default="position")
    ap.add_argument("--frames", type=Path, default=None, help="default outputs/probe_where/frames_<variant>.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="only the first N scenes (quick check)")
    ap.add_argument("--name", default=None, help="output file name (default <backend>_<variant>.json, which "
                    "stage3_eval.py reads: run that one on the test scenes' frames)")
    a = ap.parse_args()
    fr = dict(np.load(a.frames or KAIROS / "outputs" / "probe_where" / f"frames_{a.variant}.npz"))
    n = len(fr["seed"]) if a.limit is None else min(a.limit, len(fr["seed"]))
    model = (GDino if a.backend == "gdino" else Qwen)(a.device)
    out_path = KAIROS / "outputs" / "pointer" / (a.name or f"{a.backend}_{a.variant}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res, errs, px_errs, t0 = {}, [], [], time.time()
    for i in range(n):
        depth = fr["depth"][i].astype(np.float32)
        pts, info = model(fr["cam_high"][i], depth)
        res[str(int(fr["seed"][i]))] = pts
        row = []
        for k in range(2):
            if pts[k] is None:
                errs.append(np.nan)
                row.append("missing")
                continue
            px_errs.append(float(np.hypot(*(np.array(pts[k]) - fr["oracle_px"][i, k]))))
            w = lift(pts[k], depth, fr["K"], fr["ext"])
            errs.append(np.nan if w is None else 100 * float(np.linalg.norm(w - fr["handles"][i, k])))
            row.append(f"{px_errs[-1]:.0f}px {errs[-1]:.1f}cm")
        print(f"{int(fr['seed'][i])}: {' | '.join(row)}  {str(info)[:120]}", flush=True)
    e = np.array(errs)
    summary = {"n_scenes": n, "found": int(np.isfinite(e).sum()), "of": len(e),
               "median_cm": float(np.nanmedian(e)), "within_2cm": float(np.mean(e < 2)),
               "within_4cm": float(np.mean(e < 4)), "median_px": float(np.median(px_errs)) if px_errs else None,
               "seconds_per_scene": round((time.time() - t0) / n, 2)}
    res["_eval"] = summary
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
