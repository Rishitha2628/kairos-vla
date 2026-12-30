"""World-model generalisation, Stage 3: SmolVLA + a world-model reach planner at new pot positions.

    ~/kairos/.venv/bin/python ~/kairos/src/thermal_guard.py -- ~/kairos/.venv/bin/python ~/kairos/src/stage3_eval.py \
        --model-dir outputs/smolvla_baseline/final --world-model outputs/world_model3 --variant position --episodes 50

Same protocol, scenes and smoothed SmolVLA as step4_eval.py (noise seed 1). SmolVLA drives until the chunk it is
about to execute closes a gripper (its grasp). There, instead:
  1. refine  up to --refine-steps times: the world model (planner.ReachPlanner) picks a small arm correction
             that makes the wrist views look like the demos just before grasping; 8 steps are executed, then it
             re-plans from the new camera images. Stops early when no correction is predicted to help.
             --per-arm: each arm's correction is chosen by its own wrist camera (planner.ReachPlanner per_arm).
             --patience P: the goal score of the *real* wrist views is tracked; stop after P corrections without
             improvement, then move each arm back to the pose where its real wrist view scored best.
             --stop-at D (with --world-model outputs/world_model4, whose score is the distance probe's estimate
             in cm): stop refining once the real wrist views put both hands within D cm of their handles.
             --servo-steps S (world_model4): then up to S direct moves: the probe also estimates where each handle
             is relative to its hand (cm, from the wrist view alone); each hand moves part of that way (the
             robot's own kinematic model converts it to joint changes), re-reading the probe after every move,
             until both hands read under --stop-at.
  2. close   both grippers close over 15 steps with the arm held still (--grab fixed), or SmolVLA's next
             chunk runs unchanged and SmolVLA grasps itself (--grab policy);
  3. SmolVLA takes over again (the lift). At most --max-grasps such interventions per episode.
--refine-steps 0 is the control: the same intercept-and-close without the world model.
Per episode the hand-handle distance before and after each refine phase is logged (from the simulator,
for analysis only; the planner never sees it).

Output: outputs/eval/<tag>/<task>_<variant>.json, tag = smolvla_baseline_smooth_ns1_reach<R>[_perarm][_back<P>][_policygrab][_stop<D>][_servo<S>][_wm4]
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import transforms3d as t3d

import step4_eval as ev
import camera_target
from sim_video import ShowcaseCamera
from action_smoothing import ChunkSmoother

KAIROS = ev.KAIROS
GRIP = [6, 13]
ARMS = [list(range(6)), list(range(7, 13))]  # left, right arm joints in the 14-dim qpos


def hand_dist(env):
    tcp = [np.array(env.robot.get_left_tcp_pose()[:3]), np.array(env.robot.get_right_tcp_pose()[:3])]
    return [round(float(np.linalg.norm(t - np.array(env.pot.get_contact_point(i)[:3]))), 4) for i, t in enumerate(tcp)]


class Kin:
    """Each arm's TCP pose as a function of its joints, from the robot's own kinematic model (pinocchio); used to
    turn "move the hand by this much" into joint changes. No knowledge of the scene."""

    def __init__(self, robot):
        self.arms = []
        for side in ("left", "right"):
            ent, ee = getattr(robot, f"{side}_entity"), getattr(robot, f"{side}_ee")
            names = [j.get_name() for j in ent.get_active_joints()]
            links = [link.get_name() for link in ent.get_links()]
            self.arms.append({
                "ent": ent, "model": ent.create_pinocchio_model(),
                "idx": [names.index(j.get_name()) for j in getattr(robot, f"{side}_arm_joints")],
                "link": links.index(ee.get_child_link().get_name()), "in_child": ee.get_pose_in_child(),
                "rot": getattr(robot, f"{side}_global_trans_matrix") @ getattr(robot, f"{side}_delta_matrix"),
                "bias": getattr(robot, f"{side}_gripper_bias")})

    def tcp(self, k, q):
        """full qpos of arm k's articulation -> TCP position (3,) and rotation (3, 3) in the world frame."""
        a = self.arms[k]
        a["model"].compute_forward_kinematics(q)
        pose = a["ent"].get_root_pose() * a["model"].get_link_pose(a["link"]) * a["in_child"]
        rot = pose.to_transformation_matrix()[:3, :3] @ a["rot"]
        return pose.p + rot @ np.array([a["bias"], 0, 0]), rot

    def step(self, k, offset):
        """joint change (6,) that moves TCP k by `offset` (m, in its own TCP frame) and keeps its orientation."""
        a = self.arms[k]
        q = a["ent"].get_qpos().astype(np.float64)
        p0, r0 = self.tcp(k, q)
        jac, eps = np.zeros((6, len(a["idx"]))), 1e-4
        for i, j in enumerate(a["idx"]):
            dq = q.copy()
            dq[j] += eps
            p1, r1 = self.tcp(k, dq)
            rd = r0.T @ r1
            jac[:3, i] = (p1 - p0) / eps
            jac[3:, i] = 0.5 * np.array([rd[2, 1] - rd[1, 2], rd[0, 2] - rd[2, 0], rd[1, 0] - rd[0, 1]]) / eps
        target = np.concatenate([r0 @ offset, np.zeros(3)])
        return jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), target)  # damped least squares


def hand_offset(env):
    """Each handle's position in its hand's TCP frame (m), for analysis only (as collect_rollouts.hand_offset)."""
    out = []
    for i, pose in enumerate((env.robot.get_left_tcp_pose(), env.robot.get_right_tcp_pose())):
        p, q = np.array(pose[:3]), np.array(pose[3:])
        out.append(t3d.quaternions.quat2mat(q).T @ (np.array(env.pot.get_contact_point(i)[:3]) - p))
    return out


def render_recorded(env, rec, out, seed, instruction, seen):
    """Re-render the 3 policy cameras at every recorded sim state (no physics step) -> <out>/seed<N>/:
    cam_high.mp4, cam_left_wrist.mp4, cam_right_wrist.mp4 (15 fps), meta.npz (state, action (T, 14), instruction,
    seen, check = mean abs pixel difference to the head images the policy saw during the run, 0-255)."""
    import imageio.v2 as imageio
    import sapien
    tmp = out / f"partial_{seed}"
    tmp.mkdir(parents=True, exist_ok=True)
    writers = {k: imageio.get_writer(tmp / f"{k}.mp4", fps=15, codec="libx264", quality=8, macro_block_size=8,
                                     ffmpeg_params=["-threads", "1"]) for k in ev.CAMERAS}
    check = []
    for t, (ql, qr, pp, pq) in enumerate(rec["sim"]):
        env.robot.left_entity.set_qpos(ql)
        env.robot.right_entity.set_qpos(qr)
        env.pot.actor.set_root_pose(sapien.Pose(pp[:3], pp[3:]))
        env.pot.actor.set_qpos(pq)
        env._update_render()
        env.cameras.update_picture()
        rgb = env.cameras.get_rgb()
        for k, v in ev.CAMERAS.items():
            writers[k].append_data(rgb[v]["rgb"])
        if t in rec["check"]:
            check.append(float(np.abs(rgb["head_camera"]["rgb"].astype(np.float32) - rec["check"][t]).mean()))
    for w in writers.values():
        w.close()
    np.savez(tmp / "meta.npz", state=np.array(rec["state"]), action=np.array(rec["action"]), instruction=instruction,
             seen=np.array(seen), check=np.array(check))
    tmp.rename(out / f"seed{seed}")  # complete episodes only match seed*
    print(f"    recorded {len(rec['sim'])} frames, re-render vs live pixel diff {np.round(check, 2).tolist()}", flush=True)


def run_episode(env, args_env, sock, seed, idx, instruction, step_lim, a):
    env.setup_demo(now_ep_num=idx, seed=seed, is_test=True, **args_env)
    kin = Kin(env.robot) if a.servo_steps or a.lift else None  # noqa
    camera = ShowcaseCamera(env, width=a.video_height * 16 // 9, height=a.video_height, fps=15) if a.videos else None
    if camera:
        camera.capture()
    env.step_lim = step_lim
    env.set_instruction(instruction=instruction)
    ev.request(sock, {"cmd": "reset", "noise_seed": a.noise_seed * 1_000_003 + seed})
    smoother, grasps, t0 = ChunkSmoother(), [], time.time()
    release = False  # --grab policy: SmolVLA's next chunk runs unchanged after a refine phase

    def done():
        return env.eval_success or env.take_action_cnt >= env.step_lim

    pot_z = []  # analysis only
    cam_info = {}
    if a.target == "camera":  # handles located once in the head camera (+ depth) before anything moves
        handles, px = camera_target.locate(env, a.pointer, seed, a.variant)
        cam_info = {"cam_err_cm": [None if h is None else round(100 * float(np.linalg.norm(
            h - np.array(env.pot.get_contact_point(i)[:3]))), 2) for i, h in enumerate(handles)]}  # analysis only

    def probe(images):  # hand-to-handle offsets [[dist, x, y, z] cm] per arm
        if a.target == "camera":
            return camera_target.offsets(kin, handles)
        return ev.request(sock, {"cmd": "probe", "images": images})["probe"]
    states = {"robot_left": [], "robot_right": [], "pot_pose": [], "pot_qpos": [], "tcp": []}

    def log_state():  # for replay_video.py: the exact run, re-rendered afterwards (rendering during a run changes it)
        states["robot_left"].append(env.robot.left_entity.get_qpos().copy())
        states["robot_right"].append(env.robot.right_entity.get_qpos().copy())
        pose = env.pot.actor.get_root_pose()
        states["pot_pose"].append(np.concatenate([pose.p, pose.q]))
        states["pot_qpos"].append(env.pot.actor.get_qpos().copy())
        states["tcp"].append(np.array(env.robot.get_left_tcp_pose() + env.robot.get_right_tcp_pose()))

    if a.save_states:
        log_state()

    # --record: per action the policy state, the commanded action and the sim state; camera images are rendered
    # afterwards from the sim states, for successful episodes only (rendering every step overheats the laptop)
    rec = {"state": [], "action": [], "sim": [], "check": {}}

    def execute(actions):
        for action in actions:
            if a.record:
                rob = env.robot
                rec["state"].append(np.array(rob.get_left_arm_jointState() + rob.get_right_arm_jointState(), np.float32))
                rec["action"].append(np.asarray(action, dtype=np.float32))
                pose = env.pot.actor.get_root_pose()
                rec["sim"].append((rob.left_entity.get_qpos().copy(), rob.right_entity.get_qpos().copy(),
                                   np.concatenate([pose.p, pose.q]), env.pot.actor.get_qpos().copy()))
            env.take_action(action, action_type="qpos")
            if a.save_states:
                log_state()
            if camera:
                camera.capture()
            if grasps:
                pot_z.append(float(env.pot.get_pose().p[2]))
            if done():
                return

    def observe():
        obs = env.get_obs()
        if a.record and len(rec["check"]) < 4:  # what the policy saw, to check the re-rendered frames against
            rec["check"][len(rec["action"])] = obs["observation"]["head_camera"]["rgb"].copy()
        return {k: obs["observation"][v]["rgb"] for k, v in ev.CAMERAS.items()}, \
            np.asarray(obs["joint_action"]["vector"], dtype=np.float32)

    while not done():
        images, state = observe()
        reply = ev.request(sock, {"cmd": "act", "images": images, "state": state, "task": instruction})
        chunk = smoother.next(reply["actions"], a.n_action_steps)[:a.n_action_steps]
        closes = (chunk[:, GRIP].min() < 0.45) and (state[GRIP].min() >= 0.45)
        if not closes or release or len(grasps) >= a.max_grasps:
            execute(chunk)
            release = False
            continue
        g = {"at_action": int(env.take_action_cnt), "dist_before": hand_dist(env), "steps": []}
        best_real, best_pose, stale = [np.inf, np.inf], [None, None], 0

        def track(real, state):  # remember each arm's pose with the best real wrist view; True if any improved
            better = False
            for k in range(2):
                if real[k] < best_real[k] - a.min_gain / 2:
                    best_real[k], best_pose[k], better = real[k], state[ARMS[k]].copy(), True
            return better

        for _ in range(a.refine_steps):
            images, state = observe()
            r = ev.request(sock, {"cmd": "refine", "images": images, "state": state, "per_arm": a.per_arm,
                                  "min_gain": a.min_gain})
            g["steps"].append([round(r["score"], 4), round(r["stay"], 4)] + [round(x, 4) for x in r["real"]])
            stale = 0 if track(r["real"], state) else stale + 1
            if a.stop_at and max(r["real"]) < a.stop_at:  # both hands look close enough to grasp
                g["arrived"] = True
                break
            if a.patience and stale >= a.patience:  # the real views stopped improving
                break
            if r["score"] > r["stay"] - a.min_gain:  # no correction is predicted to help
                break
            execute(r["actions"])
            if done():
                break
        if (a.patience or a.best_pose) and g["steps"] and not done():
            images, state = observe()
            real = ev.request(sock, {"cmd": "goal", "images": images})["real"]
            track(real, state)
            back = [best_pose[k] is not None and real[k] > best_real[k] + a.min_gain / 2 for k in range(2)]
            g["dist_refined"], g["back"] = hand_dist(env), back
            if any(back):  # return those arms to their best-scoring pose over 8 steps, grippers held
                target = state.copy()
                for k in range(2):
                    if back[k]:
                        target[ARMS[k]] = best_pose[k]
                execute(state[None] + np.linspace(0, 1, 9)[1:, None] * (target - state)[None])
        if a.servo_steps and not g.get("arrived") and not done():  # final approach along the probe's direction
            g["servo"] = []
            best_d, best_q = [np.inf, np.inf], [None, None]  # --probe-best: each arm's pose the probe rated closest

            def keep(pr, state):
                for k in range(2):
                    if pr[k][0] < best_d[k]:
                        best_d[k], best_q[k] = pr[k][0], state[ARMS[k]].copy()

            for _ in range(a.servo_steps):
                images, state = observe()
                pr = probe(images)
                keep(pr, state)
                if a.oracle:  # diagnostic only: the true hand-to-handle offset from the simulator instead of the probe
                    pr = [[100 * float(np.linalg.norm(o))] + (100 * o).tolist() for o in hand_offset(env)]
                g["servo"].append([round(x, 2) for p in pr for x in p])
                g.setdefault("servo_true", []).append([round(100 * float(x), 2) for o in hand_offset(env) for x in o])  # analysis only
                if max(p[0] for p in pr) < a.stop_at:
                    g["arrived"] = True
                    break
                target = state.copy()
                cands = [[np.zeros(6)], [np.zeros(6)]]  # --wm-check: per arm, the servo's move first, then alternatives
                for k in range(2):
                    d, off = pr[k][0], np.array(pr[k][1:]) / 100
                    if d < a.stop_at or d > a.servo_max_dist:  # this hand is there, or too far to trust the probe
                        continue
                    move = off * a.servo_gain
                    if a.standoff and np.linalg.norm(off[1:]) > a.lateral_tol / 100:
                        # not lined up yet: fix the sideways error first and hold `standoff` short of the handle
                        # along the approach axis (TCP x); moving in while off to the side pushes the pot
                        move = np.array([off[0] - a.standoff / 100, off[1], off[2]]) * a.servo_gain
                    norm = np.linalg.norm(move)
                    if norm > a.servo_step / 100:
                        move *= a.servo_step / 100 / norm
                    dq = kin.step(k, move)
                    dq = dq * min(1.0, 0.15 / np.abs(dq).max())  # scaled as a whole: keeps the direction
                    target[ARMS[k]] += dq
                    side = kin.step(k, np.array([0.0, move[1], move[2]]))
                    cands[k] = [dq, 0.5 * dq, side * min(1.0, 0.15 / max(np.abs(side).max(), 1e-9)), np.zeros(6)]
                if a.wm_check and len(cands[0]) + len(cands[1]) > 2:
                    # the learned world model imagines each alternative (other arm doing its servo move) and the probe
                    # scores the imagined wrist views; the servo's move is replaced only if one is clearly better
                    rows, owner = [], []
                    for k in range(2):
                        for c in cands[k]:
                            dl = np.concatenate([cands[0][0], cands[1][0]])
                            dl[6 * k:6 * k + 6] = c
                            rows.append(dl)
                            owner.append(k)
                    pred = ev.request(sock, {"cmd": "check", "images": images, "state": state,
                                             "deltas": np.array(rows, np.float32)})["pred"]
                    pick = []
                    for k in range(2):
                        idx = [i for i, o in enumerate(owner) if o == k]
                        sc = [pred[i][k] for i in idx]
                        j = int(np.argmin(sc))
                        if j != 0 and sc[0] - sc[j] > a.wm_margin:
                            target[ARMS[k]] = state[ARMS[k]] + cands[k][j]
                        else:
                            j = 0
                        pick.append(j)
                    g.setdefault("wm_pick", []).append(pick)
                if np.allclose(target, state):
                    break
                execute(np.concatenate([state[None] + np.linspace(0, 1, 7)[1:, None] * (target - state)[None],
                                        np.repeat(target[None], a.settle, 0)]))  # 6 steps there, then settle
                if done():
                    break
            if a.probe_best and not done():  # return arms that the probe says ended further than their best pose
                images, state = observe()
                pr = probe(images)
                keep(pr, state)
                back = [best_q[k] is not None and pr[k][0] > best_d[k] + 0.5 for k in range(2)]
                g["probe_back"] = back
                if any(back):
                    target = state.copy()
                    for k in range(2):
                        if back[k]:
                            target[ARMS[k]] = best_q[k]
                    execute(np.concatenate([state[None] + np.linspace(0, 1, 7)[1:, None] * (target - state)[None],
                                            np.repeat(target[None], 4, 0)]))
        g["dist_after"] = hand_dist(env)
        grasps.append(g)
        if done():
            break
        smoother.reset()
        if a.grab == "policy":
            release = True
            continue
        _, state = observe()
        close = np.repeat(state[None], 15, 0)
        close[:, GRIP] = np.linspace(state[GRIP], 0.0, 16)[1:]
        execute(close)
        if not done():
            _, after = observe()
            g["grip_closed"] = [round(float(x), 3) for x in after[GRIP]]
            g["dist_closed"] = hand_dist(env)
        for _ in range(a.lift):  # --lift N: both hands straight up N cm together, grippers held closed
            if done():
                break
            _, state = observe()
            target = state.copy()
            g.setdefault("lift_log", []).append(hand_dist(env) + [round(float(env.pot.get_pose().p[2]), 3)])  # analysis only
            for k in range(2):
                _, rot = kin.tcp(k, kin.arms[k]["ent"].get_qpos().astype(np.float64))
                dq = kin.step(k, rot.T @ np.array([0.0, 0.0, 0.01]))
                target[ARMS[k]] += dq * min(1.0, 0.15 / np.abs(dq).max())
            execute(state[None] + np.linspace(0, 1, 4)[1:, None] * (target - state)[None])
        if a.retry_dist and not done() and len(grasps) < a.max_grasps:  # --retry-dist: missed grab -> open and try again
            images, state = observe()
            pr = ev.request(sock, {"cmd": "probe", "images": images})["probe"]
            g["after_grab_probe"], g["after_grab_true"] = [round(p[0], 2) for p in pr], hand_dist(env)  # true: analysis only
            if max(p[0] for p in pr) > a.retry_dist:  # the wrist views say a hand is not at its handle
                g["retry"] = True
                opn = np.repeat(state[None], 10, 0)
                opn[:, GRIP] = np.linspace(state[GRIP], 1.0, 11)[1:]
                execute(opn)  # SmolVLA continues; its next close starts a new reach + grab
    if a.save_states:
        d = KAIROS / "outputs" / "eval" / a.tag_used / "states"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"seed{seed}.npz", success=bool(env.eval_success), **{k: np.array(v) for k, v in states.items()})
    if a.record and env.eval_success and rec["action"]:  # training data for fine-tuning: successful attempts only
        render_recorded(env, rec, KAIROS / a.record, seed, instruction, a.seen_phrasings)
    if camera:
        video = camera.save(str(Path("eval") / a.tag_used / "videos" /
                                f"{a.task}_{a.variant}_seed{seed}_{'ok' if env.eval_success else 'fail'}.mp4"))
    end = {"pot_z_start": round(pot_z[0], 3), "pot_z_max": round(max(pot_z), 3), "pot_z_end": round(pot_z[-1], 3),
           "dist_end": hand_dist(env)} if pot_z else {}
    return {**end, **({"video": video} if camera else {}), "seed": seed, "success": bool(env.eval_success), "actions": int(env.take_action_cnt),
            "instruction": instruction, "seconds": round(time.time() - t0, 1), "grasps": grasps, **cam_info}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--world-model", type=Path, default=KAIROS / "outputs" / "world_model3")
    p.add_argument("--task", default="lift_pot")
    p.add_argument("--variant", default="position", choices=["standard", "position"])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--n-action-steps", type=int, default=25)
    p.add_argument("--noise-seed", type=int, default=1)
    p.add_argument("--refine-steps", type=int, default=8, help="0 = control without the world model")
    p.add_argument("--min-gain", type=float, default=0.002, help="stop refining below this predicted improvement")
    p.add_argument("--max-grasps", type=int, default=2)
    p.add_argument("--per-arm", action="store_true", help="choose each arm's correction by its own wrist camera")
    p.add_argument("--stop-at", type=float, default=0.0, help="cm, world_model4 only: stop when both hands look this close")
    p.add_argument("--servo-steps", type=int, default=0,
                   help="world_model4 only: after refining, up to this many moves along the probe's handle direction")
    p.add_argument("--servo-gain", type=float, default=0.6, help="fraction of the probe's offset moved per servo step")
    p.add_argument("--servo-step", type=float, default=1.5, help="cm, largest servo move")
    p.add_argument("--servo-max-dist", type=float, default=12.0, help="cm, no servo move for a hand the probe puts further")
    p.add_argument("--lift", type=int, default=0, help="cm: after closing, lift both hands straight up this far "
                   "(the robot's own kinematics) instead of leaving the lift to SmolVLA")
    p.add_argument("--best-pose", action="store_true", help="after the world-model corrections, return each arm to "
                   "the pose where the real wrist view scored best (as --patience, without stopping early)")
    p.add_argument("--wm-check", action="store_true", help="the learned world model vets each servo move among "
                   "a few alternatives (half move, sideways only, stay)")
    p.add_argument("--wm-margin", type=float, default=1.0, help="cm: imagined gain needed to override the servo")
    p.add_argument("--standoff", type=float, default=0.0, help="cm: while a hand is off to the side of its handle, "
                   "stay this far short of it along the approach axis (line up first, then move in)")
    p.add_argument("--lateral-tol", type=float, default=1.5, help="cm: sideways error counted as lined up")
    p.add_argument("--settle", type=int, default=4, help="hold steps after each servo move")
    p.add_argument("--retry-dist", type=float, default=0.0, help="cm: after a grab, reopen and retry if the probe puts a hand further")
    p.add_argument("--probe-best", action="store_true", help="after the servo, return each arm to the pose the probe rated closest")
    p.add_argument("--target", default="probe", choices=["probe", "camera"],
                   help="servo target: probe = V-JEPA 2 wrist probe; camera = handles located once in the head camera "
                   "+ depth (camera_target.py), hand poses from the joint angles")
    p.add_argument("--pointer", default="oracle", choices=["oracle", "gdino", "qwen"],
                   help="--target camera: what picks the handle pixels (oracle = perfect pointer, upper bound; "
                   "gdino / qwen = pointer.py's saved picks from the text query alone)")
    p.add_argument("--oracle", action="store_true", help="DIAGNOSTIC ONLY: the servo uses the simulator's true offset")
    p.add_argument("--patience", type=int, default=0,
                   help="stop after this many corrections without a better real wrist view, then return to the best pose (0 = off)")
    p.add_argument("--grab", default="fixed", choices=["fixed", "policy"],
                   help="after refining: fixed close with the arm held, or SmolVLA grasps itself")
    p.add_argument("--tag", default=None)
    p.add_argument("--videos", action="store_true", help="record each episode (front view, 1280x720); slows the eval")
    p.add_argument("--video-height", type=int, default=720, help="video resolution (16:9), e.g. 1080 or 2160")
    p.add_argument("--seeds", type=int, nargs="*", default=None, help="run only these seeds")
    p.add_argument("--save-states", action="store_true", help="save robot and pot states every action (replay_video.py)")
    p.add_argument("--no-expert-check", action="store_true", help="for data collection only: try every seed, not only "
                   "those RoboTwin's scripted expert solves (the test protocol), which costs an expert run per seed")
    p.add_argument("--record", type=Path, default=None, help="dir (under kairos/): save every step of each successful "
                   "episode (3 camera videos, state, commanded action) as seed<N>/, for fine-tuning SmolVLA")
    a = p.parse_args()
    model_dir = (KAIROS / a.model_dir).resolve() if not a.model_dir.is_absolute() else a.model_dir
    wm_dir = (KAIROS / a.world_model).resolve() if not a.world_model.is_absolute() else a.world_model
    tag = a.tag or f"{model_dir.parent.name}_smooth_ns{a.noise_seed}_reach{a.refine_steps}" + ("_perarm" if a.per_arm else "") \
        + (f"_back{a.patience}" if a.patience else "") + ("_best" if a.best_pose else "") + ("_policygrab" if a.grab == "policy" else "") \
        + (f"_stop{a.stop_at:g}" if a.stop_at else "") + (f"_servo{a.servo_steps}" if a.servo_steps else "") + (f"_lift{a.lift}" if a.lift else "") + ("_pbest" if a.probe_best else "") + (f"_standoff{a.standoff:g}" if a.standoff else "") + ("_wmcheck" if a.wm_check else "") + (f"_settle{a.settle}" if a.settle != 4 else "") + (f"_retry{a.retry_dist:g}x{a.max_grasps}" if a.retry_dist else "") + ("_ORACLE" if a.oracle else "") + (f"_cam{a.pointer}" if a.target == "camera" else ("_wm4" if (wm_dir / "wm4.pt").exists() else ""))
    a.tag_used = tag
    out_dir = KAIROS / "outputs" / "eval" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{a.task}_{a.variant}"
    results_path = out_dir / f"{name}.json"
    cache_path = KAIROS / "outputs" / "eval" / "expert_cache" / f"{name}.json"
    results = json.loads(results_path.read_text())["episodes"] if results_path.exists() else []
    done = {r["seed"] for r in results}
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    with open(Path(ev.CONFIGS_PATH) / "_eval_step_limit.yml") as f:
        step_lim = ev.yaml.safe_load(f)[a.task]
    ev.base.TASK = a.task
    args_env = ev.base.load_args()
    env = getattr(ev.importlib.import_module(f"envs.{a.task}"), a.task)()
    ev.hard_variants.apply(env, a.variant)
    needs_wm = a.refine_steps > 0 or (a.servo_steps > 0 and a.target == "probe") or a.retry_dist
    extra = ("--reach-planner", str(wm_dir)) if needs_wm else ()  # --target camera alone: no V-JEPA 2 loaded
    server, sock = ev.start_server(model_dir, "cuda", out_dir / f"server_{name}.log", extra)
    print(f"{name}: {tag}, {len(results)}/{a.episodes} done", flush=True)

    def save():
        n_ok = sum(r["success"] for r in results)
        results_path.write_text(json.dumps({
            "model_dir": str(model_dir), "world_model": str(wm_dir), "task": a.task, "variant": a.variant,
            "noise_seed": a.noise_seed, "refine_steps": a.refine_steps, "min_gain": a.min_gain,
            "max_grasps": a.max_grasps, "grab": a.grab, "per_arm": a.per_arm, "patience": a.patience,
            "stop_at": a.stop_at, "servo_steps": a.servo_steps, "lift": a.lift, "best_pose": a.best_pose,
            "servo_gain": a.servo_gain, "servo_step": a.servo_step, "servo_max_dist": a.servo_max_dist, "probe_best": a.probe_best, "oracle": a.oracle, "retry_dist": a.retry_dist, "standoff": a.standoff,
            "lateral_tol": a.lateral_tol, "settle": a.settle, "wm_check": a.wm_check, "wm_margin": a.wm_margin, "no_expert_check": a.no_expert_check, "target": a.target, "pointer": a.pointer, "success_rate": n_ok / len(results) if results else None,
            "successes": n_ok, "episodes_run": len(results), "episodes": results}, indent=1))

    try:
        seed = a.seed_start
        last = max(a.seeds) + 1 if a.seeds else a.seed_start + 20 * a.episodes
        while len(results) < a.episodes and seed < last:
            if seed in done or (a.seeds and seed not in a.seeds):
                seed += 1
                continue
            if a.no_expert_check:  # data collection: any scene; the objects (for the instruction) are the same in all
                check = {"info": next(v["info"] for v in cache.values() if v["solvable"])}
            else:
                check = ev.expert_check(env, args_env, seed, cache, cache_path)
                if not check["solvable"]:
                    seed += 1
                    continue
            candidates = ev.generate_episode_descriptions(a.task, [check["info"]], a.episodes, seed=seed)[0]["seen"]
            instruction = random.Random(f"{seed}:select").choice(candidates) if candidates else a.task
            a.seen_phrasings = candidates or [instruction]
            r = run_episode(env, args_env, sock, seed, len(results), instruction, step_lim, a)
            env.close_env(clear_cache=(len(results) % 5 == 4))
            results.append(r)
            save()
            n_ok = sum(x["success"] for x in results)
            gs = " ".join(f"{max(g['dist_before']) * 100:.1f}->{max(g['dist_after']) * 100:.1f}cm({len(g['steps'])})"
                          for g in r["grasps"]) or "no grasp"
            print(f"  [{len(results):2d}/{a.episodes}] seed {seed}: {'SUCCESS' if r['success'] else 'fail   '} "
                  f"{r['actions']:3d} actions {r['seconds']:4.0f}s | {gs} | running {n_ok}/{len(results)}", flush=True)
            seed += 1
    finally:
        try:
            ev.request(sock, {"cmd": "close"})
        except OSError:
            pass
        server.wait(timeout=60)
    n_ok = sum(r["success"] for r in results)
    print(f"\n{name}: {n_ok}/{len(results)} = {100 * n_ok / max(1, len(results)):.0f}% success -> {results_path}")


if __name__ == "__main__":
    main()
