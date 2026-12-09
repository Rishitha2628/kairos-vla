"""Sharper reach, step 2: 8x8 wrist features for every frame the world model trains on, PCA-compressed.

    nice -n 19 ~/kairos/.venv/bin/python ~/kairos/src/thermal_guard.py -- \
        ~/kairos/.venv-train/bin/python ~/kairos/src/encode_wrist8.py

The 4x4 grid averages each wrist image down to 16 tiles, too coarse to tell a hand 2 cm from a handle from one
5 cm away. Here the same frozen V-JEPA 2 tokens (16x16 x 1408, layer-normed) are pooled to 8x8 instead and each
tile is projected onto the top --dim principal components (fitted on a sample of all sources), so 8x8 x 192
takes less space than 4x4 x 1408.

Sources (same frames as the 4x4 files, so rows line up):
  demos     the lift_pot demos, every frame (dataset rows)
  rollouts  outputs/rollouts/lift_pot, every 4th frame
  play      outputs/play/lift_pot, every 4th frame
  near      outputs/near/lift_pot (collect_rollouts.py --near), every 4th frame; also the 4x4 head-camera grid
            (outputs/near/lift_pot/vjepa2_stride4.pt, head camera only), which the other sources already have
For comparison every frame also gets stage0_analyze.py's 4x4 goal score per wrist (goal4).

Output: outputs/wrist8/{pca.pt, <source>.pt}; <source>.pt has seed, frame (rows for demos), goal4 (N, 2) and
per wrist (N, 64, dim) fp16. Resumable per source (a part file every 25 episodes).
"""
import argparse
import json
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torchcodec.decoders import VideoDecoder

import stage0_analyze
from step5_vjepa_embeddings import DIM, GRID, IMG_SIZE, KAIROS, MEAN, STD, TUBELET, load_encoder

WRISTS = ["cam_left_wrist", "cam_right_wrist"]
DATASET = KAIROS / "data" / "robotwin_clean_2task"
OUT = KAIROS / "outputs" / "wrist8"
STRIDE = 4


@torch.no_grad()
def tokens(encoder, images, device, dtype=torch.float16):
    """images (B, 3, H, W) in [0, 1] -> layer-normed tokens (B, 16, 16, 1408) float32 on device (as encode())."""
    x = F.interpolate(images.to(device).float(), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    x = ((x - MEAN.to(device)) / STD.to(device)).to(dtype)
    with torch.autocast("cuda", dtype=dtype, enabled=device != "cpu"):
        h = encoder(x.unsqueeze(2).repeat(1, 1, TUBELET, 1, 1))
    return F.layer_norm(h.float(), (DIM,)).view(-1, GRID, GRID, DIM)


def pool(h, n):
    """(B, 16, 16, D) -> (B, n*n, D)"""
    return F.avg_pool2d(h.permute(0, 3, 1, 2), GRID // n).flatten(2).transpose(1, 2)


def sources():
    """-> {name: list of (seed or None, video paths per camera, frame indices)}."""
    tasks = {r["episode_index"]: r["robotwin_task"] for r in json.loads((DATASET / "meta" / "instructions.json").read_text())}
    t = pq.read_table(next((DATASET / "data").rglob("*.parquet")), columns=["episode_index"])
    ep = torch.tensor(t["episode_index"].to_numpy())
    rows = torch.nonzero(torch.isin(ep, torch.tensor([e for e in tasks if tasks[e] == "lift_pot"]))).squeeze(1)
    vid = {c: DATASET / "videos" / f"observation.images.{c}" / "chunk-000" / "file-000.mp4" for c in WRISTS + ["cam_high"]}
    out = {"demos": [(None, vid, rows[i:i + 400].tolist()) for i in range(0, len(rows), 400)]}
    for name in ("rollouts", "play", "near"):
        root = KAIROS / "outputs" / name / "lift_pot"
        eps = sorted(d for d in root.glob("seed*") if d.is_dir() and not d.name.endswith(".tmp"))
        out[name] = [(int(d.name[4:]), {c: d / f"{c}.mp4" for c in WRISTS + ["cam_high"]}, None) for d in eps]
    return out


def frames_of(item):
    seed, vids, idx = item
    if idx is None:
        idx = list(range(0, len(VideoDecoder(str(vids[WRISTS[0]]))), STRIDE))
    return idx


def load(vids, cam, idx):
    return VideoDecoder(str(vids[cam])).get_frames_at(idx).data.float().div(255)


def fit_pca(encoder, srcs, dim, device, per_source=(400, 400, 500, 700)):
    rng = random.Random(0)
    s = torch.zeros(DIM, dtype=torch.float64, device=device)
    s2 = torch.zeros(DIM, DIM, dtype=torch.float64, device=device)
    n = 0
    for (name, items), k in zip(srcs.items(), per_source):
        chosen = rng.sample(items, min(len(items), 40))
        n_frames = 0
        for it in chosen:
            idx = frames_of(it)
            idx = sorted(rng.sample(idx, min(len(idx), max(1, k // len(chosen)))))
            for cam in WRISTS:
                imgs = load(it[1], cam, idx)
                for j in range(0, len(imgs), 8):
                    x = pool(tokens(encoder, imgs[j:j + 8], device), 8).flatten(0, 1).double()  # (b*64, 1408)
                    s += x.sum(0)
                    s2 += x.T @ x
                    n += len(x)
            n_frames += len(idx)
        print(f"  PCA sample: {name} {n_frames} frames", flush=True)
    mean = s / n
    cov = s2 / n - torch.outer(mean, mean)
    val, vec = torch.linalg.eigh(cov)
    val, vec = val.flip(0), vec.flip(1)
    explained = (val[:dim].sum() / val.sum()).item()
    print(f"PCA: {n} tiles, top {dim} components explain {100 * explained:.1f}% of the variance", flush=True)
    return {"mean": mean.float().cpu(), "components": vec[:, :dim].float().cpu(), "explained": explained,
            "std": val[:dim].clamp_min(1e-8).sqrt().float().cpu()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = a.device
    encoder = load_encoder(device, torch.float16)
    srcs = sources()
    print(", ".join(f"{k}: {len(v)} parts" for k, v in srcs.items()), flush=True)
    if not (OUT / "pca.pt").exists():
        torch.save(fit_pca(encoder, srcs, a.dim, device), OUT / "pca.pt")
    pca = torch.load(OUT / "pca.pt", weights_only=True)
    mean, comps = pca["mean"].to(device), pca["components"].to(device)
    goals = {c: g["grid"].to(device) for c, g in stage0_analyze.demo_goals().items()}  # (100, 16, 1408)

    def goal4(grid4, cam):  # stage0's score for one wrist: L1 to the nearest goal frame
        return torch.stack([(grid4[i:i + 1, None] - goals[cam][None]).abs().mean((-1, -2)).min(1).values
                            for i in range(len(grid4))]).squeeze(1)

    for name, items in srcs.items():
        out, part = OUT / f"{name}.pt", OUT / f"{name}.part.pt"
        if out.exists():
            continue
        done = torch.load(part, weights_only=True) if part.exists() else {"keys": []}
        head = {"seed": [], "frame": [], "cam_high": []} if name == "near" else None
        if name == "near" and "head" in done:
            head = done["head"]
        t0, n_img = time.time(), 0
        for i, it in enumerate(items):
            key = it[0] if it[0] is not None else i
            if key in done["keys"]:
                continue
            idx = frames_of(it)
            res = {}
            for cam in WRISTS + (["cam_high"] if name == "near" else []):
                imgs = load(it[1], cam, idx)
                p8, p4 = [], []
                for j in range(0, len(imgs), a.batch_size):
                    h = tokens(encoder, imgs[j:j + a.batch_size], device)
                    p4.append(pool(h, 4))
                    if cam != "cam_high":
                        p8.append(((pool(h, 8) - mean) @ comps).half().cpu())
                n_img += len(imgs)
                p4 = torch.cat(p4)
                if cam != "cam_high":
                    res[cam] = torch.cat(p8)
                    res[cam + "_goal4"] = goal4(p4, cam).cpu()
                if cam == "cam_high":
                    head[cam].append(p4.view(-1, 4, 4, DIM).half().cpu())
            if name == "demos" and i == 0:  # rows line up with step5_vjepa_embeddings.py's 4x4 file
                old = torch.load(DATASET / "vjepa2" / "cam_left_wrist_vitg.pt", weights_only=True, mmap=True)["grid"]
                h = tokens(encoder, load(it[1], "cam_left_wrist", idx[:4]), device)
                cos = F.cosine_similarity(pool(h, 4).flatten(1).cpu(), old[idx[:4]].float().flatten(1)).min().item()
                assert cos > 0.98, f"demo frames misaligned (cos {cos:.3f})"
            done["keys"].append(key)
            n = len(idx)
            done.setdefault("seed", []).append(torch.full((n,), -1 if it[0] is None else it[0]))
            done.setdefault("frame", []).append(torch.tensor(idx))
            done.setdefault("goal4", []).append(torch.stack([res[c + "_goal4"] for c in WRISTS], 1))
            for c in WRISTS:
                done.setdefault(c, []).append(res[c])
            if name == "near":
                head["seed"].append(torch.full((n,), it[0]))
                head["frame"].append(torch.tensor(idx))
            if i % 25 == 24 or i == len(items) - 1:
                if name == "near":
                    done["head"] = head
                torch.save(done, part)
                rate = n_img / (time.time() - t0)
                print(f"{time.strftime('%H:%M:%S')} {name}: {len(done['keys'])}/{len(items)} parts, {rate:.1f} images/s",
                      flush=True)
        result = {"seed": torch.cat(done["seed"]), "frame": torch.cat(done["frame"]), "goal4": torch.cat(done["goal4"]),
                  "dim": a.dim, **{c: torch.cat(done[c]) for c in WRISTS}}
        torch.save(result, out)
        if name == "near":
            torch.save({"seed": torch.cat(head["seed"]), "frame": torch.cat(head["frame"]), "stride": STRIDE,
                        "cameras": ["cam_high"], "cam_high": torch.cat(head["cam_high"])},
                       KAIROS / "outputs" / "near" / "lift_pot" / "vjepa2_stride4.pt")
        part.unlink(missing_ok=True)
        print(f"saved {out}: {len(result['seed'])} frames, {out.stat().st_size / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
