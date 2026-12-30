"""Handle targets from the main (head) camera: a 2-D point in the image + the depth image -> a 3-D point.

Used by stage3_eval.py --target camera: once per attempt, before the arms move, each handle is located in the head
camera (by a pointer: --pointer oracle = the true handle point projected into the image, as an upper bound for the
geometry; a vision-language pointer later), lifted to 3-D with the depth image and the camera's calibration, and
kept fixed. During the servo the hand-to-handle offset is then this point minus the hand position from the arm's
own joint angles (forward kinematics) - no wrist camera, no learned probe, no simulator labels.

Check (no robot motion):
    ~/kairos/.venv/bin/python ~/kairos/src/camera_target.py --variant position --n 20
prints, per scene, the 3-D error of the camera estimate vs the true handle point and whether the handle is visible.
"""
import argparse
import importlib

import numpy as np

HEAD = "head_camera"


def head_view(env):
    """rgb (H, W, 3), depth (H, W) in m, intrinsic K (3, 3), world->camera extrinsic (3, 4) [OpenCV]"""
    env._update_render()
    env.cameras.update_picture()
    rgb = env.cameras.get_rgb()[HEAD]["rgb"]
    depth = env.cameras.get_depth()[HEAD]["depth"] / 1000.0
    cfg = env.cameras.get_config()[HEAD]
    return rgb, depth, np.asarray(cfg["intrinsic_cv"]), np.asarray(cfg["extrinsic_cv"])[:3]


def project(p_world, K, ext):
    """world point -> pixel (u, v) and camera-frame depth (m)"""
    pc = ext[:, :3] @ p_world + ext[:, 3]
    uv = K @ pc
    return uv[:2] / uv[2], pc[2]


def lift(uv, depth, K, ext, patch=2):
    """pixel (u, v) + depth image -> world point; depth = median of the valid pixels in a small patch"""
    h, w = depth.shape
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return None
    win = depth[max(0, v - patch):v + patch + 1, max(0, u - patch):u + patch + 1]
    win = win[win > 0]
    if win.size == 0:
        return None
    z = float(np.median(win))
    pc = z * np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    R, t = ext[:, :3], ext[:, 3]
    return R.T @ (pc - t)


def oracle_points(env, K, ext):
    """a perfect pointer: for each handle (task contact point 0 = left, 1 = right), the pot pixel in the head image
    nearest to where that point projects (the contact point itself is the gripper target, in the air next to the
    thin handle, so its own pixel shows the table behind)"""
    cam = env.cameras.static_camera_list[env.cameras.static_camera_name.index(HEAD)]
    lab = cam.get_picture("Segmentation")[..., 1]
    vs, us = np.nonzero(np.isin(lab, [link.entity.per_scene_id for link in env.pot.actor.get_links()]))
    out = []
    for i in (0, 1):
        uv = project(np.array(env.pot.get_contact_point(i)[:3]), K, ext)[0]
        j = np.argmin((us - uv[0]) ** 2 + (vs - uv[1]) ** 2) if len(us) else None
        out.append(None if j is None else np.array([us[j], vs[j]], float))
    return out


_saved = {}


def locate(env, pointer="oracle", seed=None, variant="position"):
    """-> [left, right] handle points in the world (m) from the head camera, or None where it failed.
    pointer: oracle (perfect pointer, upper bound) or a pointer.py backend (gdino, qwen), whose handle pixels for
    this scene's first frame were computed ahead of time (outputs/pointer/<backend>_<variant>.json)"""
    rgb, depth, K, ext = head_view(env)
    if pointer == "oracle":
        pts = oracle_points(env, K, ext)
    else:
        import json
        from pathlib import Path
        if pointer not in _saved:
            f = Path(__file__).resolve().parent.parent / "outputs" / "pointer" / f"{pointer}_{variant}.json"
            _saved[pointer] = json.loads(f.read_text())
        pts = [None if q is None else np.array(q, float) for q in _saved[pointer][str(seed)]]
    return [None if p is None else lift(p, depth, K, ext, patch=0) for p in pts], pts


def offsets(kin, handles):
    """[[dist_cm, x, y, z (cm, in the hand's TCP frame)] per arm], as the probe's output, from the fixed camera
    targets and the hand poses from the arms' joint angles; None target -> reported as very far (no move)"""
    out = []
    for k, h in enumerate(handles):
        if h is None:
            out.append([1e3, 0.0, 0.0, 0.0])
            continue
        p, rot = kin.tcp(k, kin.arms[k]["ent"].get_qpos().astype(np.float64))
        o = 100 * rot.T @ (h - p)
        out.append([float(np.linalg.norm(o))] + o.tolist())
    return out


def main():
    import step1_move_robot as base
    import hard_variants
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="position")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=820000)
    a = p.parse_args()
    base.TASK = "lift_pot"
    args_env = base.load_args()
    env = importlib.import_module("envs.lift_pot").lift_pot()
    hard_variants.apply(env, a.variant)
    errs = []
    for i, seed in enumerate(range(a.seed_start, a.seed_start + a.n)):
        env.setup_demo(now_ep_num=i, seed=seed, is_test=True, **args_env)
        rgb, depth, K, ext = head_view(env)
        row = []
        for k in (0, 1):
            true = np.array(env.pot.get_contact_point(k)[:3])
            uv, zc = project(true, K, ext)
            uv = oracle_points(env, K, ext)[k]
            est = lift(uv, depth, K, ext, patch=0)
            d_img = depth[int(round(uv[1])), int(round(uv[0]))] if est is not None else np.nan
            e = np.nan if est is None else 100 * np.linalg.norm(est - true)
            errs.append(e)
            row.append(f"{'LR'[k]}: px ({uv[0]:.0f},{uv[1]:.0f}) cam-z {zc:.3f} depth {d_img:.3f} err {e:.1f} cm "
                       f"(xyz {np.round(100 * (est - true), 1).tolist() if est is not None else None})")
        print(seed, " | ".join(row), flush=True)
        env.close_env(clear_cache=(i % 5 == 4))
    errs = np.array(errs)
    print(f"3-D error: median {np.nanmedian(errs):.2f} cm, mean {np.nanmean(errs):.2f}, max {np.nanmax(errs):.2f}, "
          f"failed {np.isnan(errs).sum()}/{len(errs)}")


if __name__ == "__main__":
    main()
