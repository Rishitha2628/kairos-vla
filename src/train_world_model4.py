"""Sharper reach, step 3: world model with 8x8 wrist features + a distance probe, trained without expert demos at
new pot positions.

    nice -n 19 ~/kairos/.venv/bin/python ~/kairos/src/thermal_guard.py -- \
        ~/kairos/.venv-train/bin/python ~/kairos/src/train_world_model4.py

Data: as train_world_model3.py (demos, attempts, play) plus the near-handle practice data (collect_rollouts.py
--near); head camera 4x4 x 1408, wrists 8x8 x 192 (encode_wrist8.py). Held out: 5 demos, 40 attempts, 30 play,
30 near recordings.
Models:
  wm4     WorldModel4: features now + state + next 8 actions -> features 8 steps later (MSE, head + wrists)
  blind4  the same without actions (does the model use them?)
  probe   DistProbe: one wrist's features -> that hand's distance to its handle and the handle's direction
          (cm, TCP frame). Labels from the simulator (play: distance; near: distance + direction), training only;
          the planner applies the probe to real and imagined wrist features.
Tests on held-out play + near:
  P  probe on real features: Spearman / AUC (<2 vs >5 cm) / mean error, overall and with the hand 1-8 cm away,
     next to the 4x4 goal score (stage0) on the same frames; direction: cosine to the true direction
  A  prediction error 8 steps ahead (head and wrists): copy-now / blind / real actions / someone else's actions
  B  the planner's question, on the near data's random corrections (the planner's kind of action): does the
     probe on the IMAGINED wrists predict how each hand's distance changes over 8 steps? Spearman(imagined
     change, true change) for wm4 vs blind4, and the probe on the real future (upper bound)
Output: outputs/world_model4/{wm4.pt, blind4.pt, probe.pt, normalization.pt, results.json}
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from stage0_analyze import auc, spearman
from train_world_model3 import cosine_lr
from world_model import DATASET, KAIROS, DistProbe, WorldModel4

WRISTS = ["cam_left_wrist", "cam_right_wrist"]
W8 = KAIROS / "outputs" / "wrist8"
NAMES = ("demo", "attempt", "play", "near")


class Data:
    def __init__(self, horizon=8, seed=0, holdout=(5, 40, 30, 30), self_labels=False):
        H = horizon
        tasks = {r["episode_index"]: r["robotwin_task"] for r in json.loads((DATASET / "meta" / "instructions.json").read_text())}
        lift = sorted(e for e in tasks if tasks[e] == "lift_pot")
        demo_head = torch.load(DATASET / "vjepa2" / "cam_high_vitg.pt", weights_only=True, mmap=True)
        roots = [None] + [KAIROS / "outputs" / n / "lift_pot" for n in ("rollouts", "play", "near")]
        self.head = [demo_head["grid"]] + [torch.load(r / "vjepa2_stride4.pt", weights_only=True, mmap=True)["cam_high"]
                                           for r in roots[1:]]
        w8 = [torch.load(W8 / f"{n}.pt", weights_only=True, mmap=True) for n in ("demos", "rollouts", "play", "near")]
        self.wrist = [{c: w[c] for c in WRISTS} for w in w8]
        pca = torch.load(W8 / "pca.pt", weights_only=True)
        self.w_std = pca["std"]  # per component; PCA outputs are already centred
        g = demo_head["grid"].flatten(1, 2)
        s, s2, n = torch.zeros(16, 1408, dtype=torch.float64), torch.zeros(16, 1408, dtype=torch.float64), 0
        for part in g.split(1024):
            s += part.double().sum(0)
            s2 += (part.double() ** 2).sum(0)
            n += len(part)
        self.h_mean = (s / n).float()
        self.h_std = (s2 / n - (s / n) ** 2).clamp_min(0).sqrt().float().clamp_min(1e-4)

        cols = {k: [] for k in ("src", "hidx", "widx", "seq", "frame", "state", "next", "actions", "dist", "offset",
                                "phase", "test", "sdist", "soffset")}

        def add(k, s, hrows, wrows, frames, st, act, d, off, ph, held, sd=None, so=None):
            base = len(cols["src"])
            pos = {int(f): i for i, f in enumerate(frames)}
            for i, f in enumerate(frames):
                f = int(f)
                j = pos.get(f + H)
                cols["src"].append(k)
                cols["hidx"].append(int(hrows[i]))
                cols["widx"].append(int(wrows[i]))
                cols["seq"].append(s)
                cols["frame"].append(f)
                cols["state"].append(st[f])
                cols["next"].append(base + j if j is not None else -1)
                cols["actions"].append(act[f:f + H] if j is not None else torch.zeros(H, 14))
                cols["dist"].append(d[f] if d is not None else torch.full((2,), float("nan")))
                cols["offset"].append(off[f] if off is not None else torch.full((2, 3), float("nan")))
                cols["phase"].append(int(ph[f]) if ph is not None else -1)
                cols["test"].append(held)
                cols["sdist"].append(sd[f] if sd is not None else torch.full((2,), float("nan")))
                cols["soffset"].append(so[f] if so is not None else torch.full((2, 3), float("nan")))

        rng = random.Random(seed)
        demo_held = set(rng.sample(lift, holdout[0]))
        table = pq.read_table(next((DATASET / "data").rglob("*.parquet")),
                              columns=["action", "observation.state", "episode_index", "frame_index"])
        d_action = torch.tensor(np.stack(table["action"].to_numpy(zero_copy_only=False)), dtype=torch.float32)
        d_state = torch.tensor(np.stack(table["observation.state"].to_numpy(zero_copy_only=False)), dtype=torch.float32)
        d_ep = torch.tensor(table["episode_index"].to_numpy())
        d_fr = torch.tensor(table["frame_index"].to_numpy())
        inv = torch.full((len(d_ep),), -1, dtype=torch.long)
        inv[w8[0]["frame"]] = torch.arange(len(w8[0]["frame"]))  # demos: frame = dataset row
        for e in lift:
            rows = torch.nonzero(d_ep == e).squeeze(1)
            assert (inv[rows] >= 0).all(), f"demo {e} not encoded"
            add(0, e, rows, inv[rows], d_fr[rows], d_state[rows], d_action[rows], None, None, None, e in demo_held)

        for k in (1, 2, 3):
            hf = torch.load(roots[k] / "vjepa2_stride4.pt", weights_only=True, mmap=True)
            assert torch.equal(hf["seed"], w8[k]["seed"]) and torch.equal(hf["frame"], w8[k]["frame"]), \
                f"{NAMES[k]}: 4x4 and 8x8 files disagree"
            seeds = sorted(set(hf["seed"].tolist()))
            held = set(random.Random(seed).sample(seeds, holdout[k]))
            for s in seeds:
                rows = torch.nonzero(hf["seed"] == s).squeeze(1)
                meta = np.load(roots[k] / f"seed{s}" / "meta.npz")
                get = lambda key: torch.from_numpy(meta[key]) if key in meta else None  # noqa: E731
                sl = np.load(KAIROS / "outputs" / "self_labels" / NAMES[k].replace("attempt", "rollouts") / f"seed{s}.npz") \
                    if self_labels else None  # self_label.py: from the robot's own grasps, no simulator labels
                add(k, s, rows, rows, hf["frame"][rows], torch.from_numpy(meta["state"]), torch.from_numpy(meta["action"]),
                    get("dist"), get("offset"), get("phase"), s in held,
                    *((torch.from_numpy(sl["dist"]), torch.from_numpy(sl["offset"])) if sl is not None else ()))

        for key in ("src", "hidx", "widx", "seq", "frame", "next", "phase", "test"):
            setattr(self, key, torch.tensor(cols[key]))
        self.state = torch.stack(cols["state"]).float()
        self.actions = torch.stack(cols["actions"]).float()
        self.dist = torch.stack(cols["dist"]).float()
        self.offset = torch.stack(cols["offset"]).float()
        self.sdist = torch.stack(cols["sdist"]).float()
        self.soffset = torch.stack(cols["soffset"]).float()
        self.kind = self.src
        ok = self.next >= 0
        self.delta_std = (self.actions[ok] - self.state[ok][:, None]).flatten(0, 1).std(0).clamp_min(1e-4)
        self.state_mean, self.state_std = self.state.mean(0), self.state.std(0).clamp_min(1e-4)
        self.horizon = H

    def rows(self, split, kinds=None, with_next=True):
        m = self.test if split == "test" else ~self.test
        if kinds is not None:
            m = m & torch.isin(self.kind, torch.tensor(kinds))
        if with_next:
            m = m & (self.next >= 0)
        return torch.nonzero(m).squeeze(1)

    def feats(self, rows):
        """-> head (B, 16, 1408), wrist (B, 128, wdim), standardized float."""
        head = torch.empty(len(rows), 16, 1408)
        wrist = torch.empty(len(rows), 128, len(self.w_std))
        for k in range(4):
            sel = torch.nonzero(self.src[rows] == k).squeeze(1)
            if len(sel):
                r = rows[sel]
                head[sel] = self.head[k][self.hidx[r]].flatten(1, 2).float()
                wrist[sel] = torch.cat([self.wrist[k][c][self.widx[r]].float() for c in WRISTS], 1)
        return (head - self.h_mean) / self.h_std, wrist / self.w_std

    def encode_actions(self, actions, state):
        return (actions - state[:, None]) / self.delta_std / 10

    def batch(self, rows, device, actions=None):
        h, w = self.feats(rows)
        th, tw = self.feats(self.next[rows].clamp_min(0))
        acts = self.actions[rows] if actions is None else actions
        return {"head": h.to(device), "wrist": w.to(device), "t_head": th.to(device), "t_wrist": tw.to(device),
                "state": ((self.state[rows] - self.state_mean) / self.state_std).to(device),
                "actions": self.encode_actions(acts, self.state[rows]).to(device)}


def train_wm(data, use_actions, args, device, name):
    torch.manual_seed(args.seed)
    model = WorldModel4(data.horizon, len(data.w_std), use_actions=use_actions).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    rows, test = data.rows("train"), data.rows("test", kinds=[2, 3])
    sched = cosine_lr(opt, args.epochs * math.ceil(len(rows) / args.batch_size))
    best, best_state, t0 = float("inf"), None, time.time()
    for epoch in range(args.epochs):
        model.train()
        for chunk in rows[torch.randperm(len(rows))].split(args.batch_size):
            b = data.batch(chunk, device)
            ph, pw = model(b["head"], b["wrist"], b["state"], b["actions"])
            loss = F.mse_loss(ph, b["t_head"]) + F.mse_loss(pw, b["t_wrist"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if epoch % 2 == 1 or epoch == args.epochs - 1:
            eh, ew = pred_error(model, data, test, device)
            err = (eh + ew).mean().item()
            if err < best:
                best, best_state = err, {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  {name:6s} epoch {epoch + 1:3d}/{args.epochs}  train {loss.item():.4f}  held-out head {eh.mean():.4f} "
                  f"wrists {ew.mean():.4f}  ({time.time() - t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def pred_error(model, data, rows, device, actions=None):
    model.eval()
    eh, ew = [], []
    for i in range(0, len(rows), 256):
        r = rows[i:i + 256]
        b = data.batch(r, device, None if actions is None else actions[i:i + 256])
        ph, pw = model(b["head"], b["wrist"], b["state"], b["actions"])
        eh.append(((ph - b["t_head"]) ** 2).mean((1, 2)).cpu())
        ew.append(((pw - b["t_wrist"]) ** 2).mean((1, 2)).cpu())
    model.train()
    return torch.cat(eh), torch.cat(ew)


def probe_samples(data, split, own=False):
    """(row, wrist) pairs with a distance label (play, near) under 30 cm (beyond: the pot was knocked over).
    own: the self-labels instead (self_label.py; attempts, play, near)."""
    rows = data.rows(split, kinds=[1, 2, 3] if own else [2, 3], with_next=False)
    dist = data.sdist if own else data.dist
    pairs = [(r, k) for k in (0, 1) for r in rows[dist[rows, k] < 0.3].tolist()]
    return torch.tensor(pairs)


def probe_targets(data, pairs, own=False):
    r, k = pairs[:, 0], pairs[:, 1]
    if own:
        return 100 * data.sdist[r, k], 100 * data.soffset[r, k]
    return 100 * data.dist[r, k], 100 * data.offset[r, k]  # cm


def wrist_of(wrist, k):
    """(B, 128, wdim) and wrist index per row (B,) -> that wrist's 64 tiles."""
    return wrist.view(len(wrist), 2, 64, -1)[torch.arange(len(wrist)), k.to(wrist.device)]


def train_probe(data, args, device):
    torch.manual_seed(args.seed)
    probe = DistProbe(len(data.w_std)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.05)
    own = args.self_labels  # train and pick the best epoch on self-labels only; no simulator labels
    pairs, test = probe_samples(data, "train", own), probe_samples(data, "test", own)
    print(f"  probe: {len(pairs)} training pairs, {len(test)} held-out ({'self-labels' if own else 'simulator labels'})",
          flush=True)
    epochs, bs = args.probe_epochs, 256
    sched = cosine_lr(opt, epochs * math.ceil(len(pairs) / bs))
    best, best_state = float("inf"), None
    for epoch in range(epochs):
        probe.train()
        for chunk in pairs[torch.randperm(len(pairs))].split(bs):
            _, w = data.feats(chunk[:, 0])
            d, off = probe_targets(data, chunk, own)
            out = probe(wrist_of(w, chunk[:, 1]).to(device), chunk[:, 1].to(device))
            has = ~torch.isnan(off[:, 0])
            loss = F.huber_loss(out[:, 0], d.to(device))
            if has.any():
                loss = loss + F.huber_loss(out[has.to(device), 1:], off[has].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
            sched.step()
        pred = run_probe(probe, data, test, device)
        err = (pred[:, 0] - probe_targets(data, test, own)[0]).abs().mean().item()
        if err < best:
            best, best_state = err, {k: v.detach().clone() for k, v in probe.state_dict().items()}
        print(f"  probe  epoch {epoch + 1:3d}/{epochs}  train {loss.item():.3f}  held-out distance error {err:.2f} cm",
              flush=True)
    probe.load_state_dict(best_state)
    return probe.eval()


@torch.no_grad()
def run_probe(probe, data, pairs, device, wrist=None):
    """-> (n, 4) cm. wrist: optional (n_rows, 128, wdim) standardized features to use instead of the real ones."""
    probe.eval()
    out = []
    for i in range(0, len(pairs), 512):
        c = pairs[i:i + 512]
        w = data.feats(c[:, 0])[1] if wrist is None else wrist[i:i + 512]
        out.append(probe(wrist_of(w, c[:, 1]).to(device), c[:, 1].to(device)).cpu())
    probe.train()
    return torch.cat(out)


@torch.no_grad()
def imagine_wrists(model, data, rows, device):
    out = []
    for i in range(0, len(rows), 256):
        b = data.batch(rows[i:i + 256], device)
        out.append(model(b["head"], b["wrist"], b["state"], b["actions"])[1].cpu())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--probe-epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=KAIROS / "outputs" / "world_model4")
    p.add_argument("--self-labels", action="store_true", help="train the probe on self_label.py's labels (no sim labels)")
    p.add_argument("--probe-only", action="store_true", help="stop after the probe and its test (reuse wm4.pt)")
    args = p.parse_args()
    device = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)
    data = Data(self_labels=args.self_labels)
    for split in ("train", "test"):
        print(f"{split}: " + ", ".join(f"{len(data.rows(split, [k]))} {n}" for k, n in enumerate(NAMES)) + " samples",
              flush=True)
    torch.save({"h_mean": data.h_mean, "h_std": data.h_std, "w_std": data.w_std, "delta_std": data.delta_std,
                "state_mean": data.state_mean, "state_std": data.state_std}, args.out / "normalization.pt")
    res = {}
    sp = spearman

    print("\nprobe: wrist features -> hand-handle distance and direction", flush=True)
    if (args.out / "probe.pt").exists():  # saved by an earlier, interrupted run
        probe = DistProbe(len(data.w_std)).to(device)
        probe.load_state_dict(torch.load(args.out / "probe.pt", weights_only=True)["state_dict"])
        probe.eval()
        print("loaded probe.pt", flush=True)
    else:
        probe = train_probe(data, args, device)
        torch.save({"state_dict": probe.state_dict(), "wdim": len(data.w_std)}, args.out / "probe.pt")
    test = probe_samples(data, "test")
    d_true, off_true = probe_targets(data, test)
    pred = run_probe(probe, data, test, device)
    g4 = torch.stack([data_goal4(data, r, k) for r, k in test.tolist()])
    near = (d_true > 1) & (d_true < 8)
    has = ~torch.isnan(off_true[:, 0]) & (d_true > 1)
    res["P"] = {
        "n": len(test), "n_1_8cm": int(near.sum()),
        "probe": {"spearman": sp(pred[:, 0], d_true), "spearman_1_8cm": sp(pred[near, 0], d_true[near]),
                  "auc_2_vs_5cm": auc(pred[d_true < 2, 0], pred[d_true > 5, 0]),
                  "mean_error_cm": (pred[:, 0] - d_true).abs().mean().item(),
                  "mean_error_1_8cm": (pred[near, 0] - d_true[near]).abs().mean().item(),
                  "direction_cosine": F.cosine_similarity(pred[has, 1:], off_true[has], dim=1).mean().item()},
        "goal4": {"spearman": sp(g4, d_true), "spearman_1_8cm": sp(g4[near], d_true[near]),
                  "auc_2_vs_5cm": auc(g4[d_true < 2], g4[d_true > 5])}}
    print(f"P. {json.dumps(res['P'], indent=1)}", flush=True)
    if args.probe_only:  # the probe is tested on simulator labels above: for reporting only, not for training
        (args.out / "results_probe.json").write_text(json.dumps(res, indent=1))
        return

    models = {}
    for name, use_actions in (("wm4", True), ("blind4", False)):
        path = args.out / f"{name}.pt"
        if path.exists():  # saved by an earlier, interrupted run
            ck = torch.load(path, weights_only=True)
            m = WorldModel4(ck["horizon"], ck["wdim"], use_actions=ck["use_actions"]).to(device)
            m.load_state_dict(ck["state_dict"])
            models[name] = m.eval()
            print(f"loaded {path}", flush=True)
            continue
        models[name] = train_wm(data, use_actions, args, device, name)
        torch.save({"state_dict": models[name].state_dict(), "horizon": data.horizon, "wdim": len(data.w_std),
                    "use_actions": use_actions}, path)

    rows = data.rows("test", kinds=[2, 3])
    gen = torch.Generator().manual_seed(0)
    wrong = data.actions[rows][torch.randperm(len(rows), generator=gen)]
    wrong = wrong - wrong[:, :1] + data.actions[rows][:, :1]
    h, w = data.feats(rows)
    th, tw = data.feats(data.next[rows])
    res["A"] = {"copy_now": [((h - th) ** 2).mean().item(), ((w - tw) ** 2).mean().item()]}
    for label, m, acts in (("blind", models["blind4"], None), ("real", models["wm4"], None), ("wrong", models["wm4"], wrong)):
        eh, ew = pred_error(m, data, rows, device, acts)
        res["A"][label] = [eh.mean().item(), ew.mean().item()]
    print("\nA. held-out play + near, error 8 steps ahead [head, wrists]: "
          + "  ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in res["A"].items()), flush=True)

    # B: on the near data's random corrections (phase 1), the planner's kind of action
    rows = data.rows("test", kinds=[3])
    rows = rows[(data.phase[rows] == 1) & (data.phase[data.next[rows]] == 1)]
    pairs = torch.tensor([(i, k) for k in (0, 1) for i in range(len(rows))])
    now = run_probe(probe, data, torch.stack([rows[pairs[:, 0]], pairs[:, 1]], 1), device)[:, 0]
    fut = run_probe(probe, data, torch.stack([data.next[rows][pairs[:, 0]], pairs[:, 1]], 1), device)[:, 0]
    true_now = 100 * data.dist[rows[pairs[:, 0]], pairs[:, 1]]
    true_fut = 100 * data.dist[data.next[rows][pairs[:, 0]], pairs[:, 1]]
    change = true_fut - true_now
    res["B"] = {"n": len(pairs)}
    for label, m in models.items():
        im = imagine_wrists(m, data, rows, device)
        imag = run_probe(probe, data, torch.stack([rows[pairs[:, 0]], pairs[:, 1]], 1), device,
                         wrist=im[pairs[:, 0]])[:, 0]
        res["B"][label] = {"spearman_change": sp(imag - now, change), "spearman_future": sp(imag, true_fut)}
    res["B"]["real_future"] = {"spearman_change": sp(fut - now, change), "spearman_future": sp(fut, true_fut)}
    print(f"\nB. near-handle corrections, 8 steps: {json.dumps(res['B'], indent=1)}", flush=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=1))


def data_goal4(data, row, k):
    """stage0's 4x4 goal score of one wrist (from encode_wrist8.py), for comparison with the probe."""
    if not hasattr(data, "_g4"):
        data._g4 = [torch.load(W8 / f"{n}.pt", weights_only=True, mmap=True)["goal4"]
                    for n in ("demos", "rollouts", "play", "near")]
    return data._g4[int(data.src[row])][int(data.widx[row]), k]


if __name__ == "__main__":
    main()
