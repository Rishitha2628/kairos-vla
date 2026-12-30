"""Does SmolVLA know where the pot is, even when it fails to act on it? (linear probes on its own features)

    ~/kairos/.venv-train/bin/python ~/kairos/src/probe_where.py \
        --models outputs/smolvla_baseline/final outputs/smolvla_ft_self/final outputs/smolvla_ft_expert/final

Input: outputs/probe_where/frames_{standard,position}.npz (probe_record.py: first frame of each scene + true pot
pose). For every scene each model gets exactly what it gets at the start of an eval episode, with one fixed noise
draw, and we keep:
  pixels     the head camera, 30x40 grey (control: how easy the position is to read straight from the image)
  vision     the head camera's 64 image tokens after SigLIP + connector (before the language model)
  kv<L>      the head camera tokens' values in VLM layer L's cache: what the action expert attends to
  kv15_all   all 3 cameras' tokens at the last layer
  actions    the first predicted chunk (50 x 14 joint targets): what the model actually does with it
Each is read out linearly (ridge regression, penalty picked by inner cross-validation) to the two handle points'
x, y (cm) and the pot yaw. Splits:
  in_range     train 80% / test 20% of the demo-range scenes
  extrapolate  train on all demo-range scenes, test on the new-position scenes (by distance from the demo centre)
  new_cv       5-fold cross-validation within the new-position scenes (is the information there at all?)
Reading the result: the information is present at new positions if new_cv is accurate; the model "knows where
but does not act on it" if the features read out well but the actions do not.

Output: outputs/probe_where/results.json (+ printed table)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from policy_server import load_final, CAMERAS

KAIROS = Path(__file__).resolve().parent.parent
LAYERS = [0, 3, 7, 11, 15]


def features(model_dir, frames, device):
    policy, pre, post = load_final(model_dir, device)
    policy.to(device).eval()
    for pipeline in (pre, post):
        for step in getattr(pipeline, "steps", []):
            if getattr(step, "device", None) not in (None, "cpu"):
                step.device = device
    m = policy.model
    cap = {}
    embed_image, vlm_forward = m.vlm_with_expert.embed_image, m.vlm_with_expert.forward

    def embed_image_hook(img):
        out = embed_image(img)
        cap.setdefault("img", []).append(out)
        return out

    def forward_hook(*args, **kw):
        out = vlm_forward(*args, **kw)
        if kw.get("fill_kv_cache") and kw.get("inputs_embeds", [None, 1])[1] is None:
            cap["kv"] = out[1]
        return out

    m.vlm_with_expert.embed_image = embed_image_hook
    m.vlm_with_expert.forward = forward_hook
    gen = torch.Generator().manual_seed(0)
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim, generator=gen).to(device)
    feats = {}
    n = len(frames["seed"])
    for i in range(n):
        cap.clear()
        policy.reset()
        batch = {f"observation.images.{c}": torch.from_numpy(frames[c][i]).permute(2, 0, 1).float().div(255)
                 .unsqueeze(0) for c in CAMERAS}
        batch["observation.state"] = torch.from_numpy(frames["state"][i]).float().unsqueeze(0)
        batch["task"] = [str(frames["instruction"][i])]
        batch = pre(batch)
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(batch, noise=noise)
        actions = post(chunk).float().cpu().numpy()[0]
        n_img = [x.shape[1] for x in cap["img"]]  # tokens per camera, in the policy's camera order
        assert len(set(n_img)) == 1 and not policy.config.add_image_special_tokens
        t = n_img[0]
        head = list(policy.config.image_features).index("observation.images.cam_high")
        row = {"vision": cap["img"][head][0], "actions": torch.from_numpy(actions)}
        for L in LAYERS:
            v = cap["kv"][L]["value_states"][0]  # (seq, kv_heads, head_dim)
            row[f"kv{L}"] = v[head * t:(head + 1) * t]
        row["kv15_all"] = cap["kv"][15]["value_states"][0][:3 * t]
        for k, v in row.items():
            feats.setdefault(k, []).append(v.float().reshape(-1).cpu().numpy().astype(np.float16))
        if i % 100 == 0:
            print(f"  {model_dir.parent.name}: {i}/{n}", flush=True)
    del policy
    torch.cuda.empty_cache()
    return {k: np.stack(v) for k, v in feats.items()}


def pixels(frames):
    import torch.nn.functional as F
    x = torch.from_numpy(frames["cam_high"]).float().mean(-1, keepdim=True).permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(x, (30, 40)).reshape(len(x), -1).numpy()


def targets(frames):
    """the two handles' x, y in cm, and the pot yaw (deg) as cos/sin"""
    h = frames["handles"][:, :, :2].reshape(len(frames["seed"]), 4) * 100
    q = frames["pot"][:, 3:]  # w, x, y, z
    yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    return h, yaw


class Ridge:
    """kernel ridge (linear kernel) on standardised features; penalty picked by 5-fold CV on the training set"""

    def fit(self, X, Y, alphas=10.0 ** np.arange(-2, 6)):
        X = X.astype(np.float64)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.ym = Y.mean(0)
        Z = (X - self.mu) / self.sd
        K = Z @ Z.T / Z.shape[1]
        folds = np.arange(len(Z)) % 5
        best = None
        for a in alphas:
            err = 0
            for f in range(5):
                tr, te = folds != f, folds == f
                c = np.linalg.solve(K[np.ix_(tr, tr)] + a * np.eye(tr.sum()), Y[tr] - Y[tr].mean(0))
                err += ((K[np.ix_(te, tr)] @ c + Y[tr].mean(0) - Y[te]) ** 2).sum()
            if best is None or err < best[0]:
                best = (err, a)
        self.alpha = best[1]
        self.Z = Z
        self.c = np.linalg.solve(K + self.alpha * np.eye(len(Z)), Y - self.ym)
        return self

    def predict(self, X):
        Z = (X.astype(np.float64) - self.mu) / self.sd
        return Z @ self.Z.T / Z.shape[1] @ self.c + self.ym


def score(pred_h, true_h, pred_yaw, true_yaw):
    err = np.linalg.norm((pred_h - true_h).reshape(-1, 2, 2), axis=-1).mean(-1)  # cm, mean of the 2 handles
    r2 = 1 - ((pred_h - true_h) ** 2).sum() / ((true_h - true_h.mean(0)) ** 2).sum()
    dyaw = np.degrees(np.abs(np.angle(np.exp(1j * (pred_yaw - true_yaw)))))
    return err, float(r2), dyaw


def probe(Xtr, htr, ytr, Xte, hte, yte):
    Ytr = np.concatenate([htr, np.cos(ytr)[:, None] * 10, np.sin(ytr)[:, None] * 10], 1)
    P = Ridge().fit(Xtr, Ytr).predict(Xte)
    return score(P[:, :4], hte, np.arctan2(P[:, 5], P[:, 4]), yte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    d = KAIROS / "outputs" / "probe_where"
    fr = {v: dict(np.load(d / f"frames_{v}.npz")) for v in ("standard", "position")}
    h = {v: targets(fr[v]) for v in fr}
    centre = h["standard"][0].reshape(-1, 2, 2).mean(1).mean(0)  # demo-range pot centre (cm)
    dist = np.linalg.norm(h["position"][0].reshape(-1, 2, 2).mean(1) - centre, axis=1)
    bins = [(0, 5), (5, 10), (10, 20)]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(fr["standard"]["seed"]))
    tr_s, te_s = perm[: int(0.8 * len(perm))], perm[int(0.8 * len(perm)):]
    folds = rng.permutation(len(fr["position"]["seed"])) % 5

    results = {"n": {v: int(len(fr[v]["seed"])) for v in fr}, "position_dist_cm": dist.round(2).tolist(),
               "standard_spread_cm": float(np.linalg.norm(h["standard"][0].reshape(-1, 2, 2).mean(1) - centre,
                                                          axis=1).max()),
               "models": {}}
    sets = [("pixels", None, {v: pixels(fr[v]) for v in fr})]
    for md in a.models:
        md = md if md.is_absolute() else KAIROS / md
        sets.append((md.parent.name, md, None))

    for name, md, F in sets:
        if F is None:
            fs = {v: features(md, fr[v], a.device) for v in fr}
            keys = list(fs["standard"])
        else:
            fs, keys = {v: {"pixels": F[v]} for v in fr}, ["pixels"]
        res = {}
        for k in keys:
            Xs, Xp = fs["standard"][k], fs["position"][k]
            (hs, ys), (hp, yp) = h["standard"], h["position"]
            e_in, r2_in, y_in = probe(Xs[tr_s], hs[tr_s], ys[tr_s], Xs[te_s], hs[te_s], ys[te_s])
            e_ex, r2_ex, y_ex = probe(Xs, hs, ys, Xp, hp, yp)
            e_cv, y_cv = np.zeros(len(Xp)), np.zeros(len(Xp))
            for f in range(5):
                tr, te = folds != f, folds == f
                e_cv[te], _, y_cv[te] = probe(Xp[tr], hp[tr], yp[tr], Xp[te], hp[te], yp[te])
            res[k] = {
                "in_range_cm": float(e_in.mean()), "in_range_r2": r2_in, "in_range_yaw_deg": float(y_in.mean()),
                "extrapolate_cm": float(e_ex.mean()), "extrapolate_r2": r2_ex, "extrapolate_yaw_deg": float(y_ex.mean()),
                "extrapolate_cm_by_dist": {f"{lo}-{hi}": float(e_ex[(dist >= lo) & (dist < hi)].mean())
                                           for lo, hi in bins if ((dist >= lo) & (dist < hi)).any()},
                "new_cv_cm": float(e_cv.mean()), "new_cv_yaw_deg": float(y_cv.mean()),
                "new_cv_cm_by_dist": {f"{lo}-{hi}": float(e_cv[(dist >= lo) & (dist < hi)].mean())
                                      for lo, hi in bins if ((dist >= lo) & (dist < hi)).any()},
            }
            print(f"{name:22s} {k:9s} in-range {e_in.mean():5.2f} cm  extrapolate {e_ex.mean():5.2f} cm  "
                  f"new-cv {e_cv.mean():5.2f} cm  yaw {y_in.mean():4.1f}/{y_ex.mean():4.1f}/{y_cv.mean():4.1f} deg",
                  flush=True)
        results["models"][name] = res
        (d / "results.json").write_text(json.dumps(results, indent=1))
    # how much the demo-centre guess is off (a probe that ignores the image)
    hp = h["position"][0]
    print(f"guess-the-centre error at new positions: "
          f"{np.linalg.norm((hp - h['standard'][0].mean(0)).reshape(-1, 2, 2), axis=-1).mean():.2f} cm")


if __name__ == "__main__":
    main()
