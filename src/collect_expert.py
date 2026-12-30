"""Fine-tuning ceiling: RoboTwin's scripted expert at new pot positions, recorded like the original demos.

    ~/kairos/.venv/bin/python ~/kairos/src/thermal_guard.py -- ~/kairos/.venv/bin/python ~/kairos/src/collect_expert.py \
        --variant position --seed-start 700000 --episodes 150 --out data/finetune_raw/expert

The expert (mplib, as in mplib_expert.py) knows the exact pot pose, which a real robot would not: this is the
"perfect data" reference for fine-tuning SmolVLA, compared with SmolVLA's own probe-guided successes
(stage3_eval.py --record) on the same seed range.
Frames every 15 physics steps, as in the demos (step3_convert_to_lerobot.py): action[t] = state[t+1].
Per successful seed: <out>/seed<N>/ in the same format as stage3_eval.py --record
(cam_high.mp4, cam_left_wrist.mp4, cam_right_wrist.mp4; meta.npz: state, action (T, 14), instruction, seen).
Failed seeds are listed in <out>/tried.json so a restart skips them.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

import step4_eval as ev
from mplib_expert import enable_mplib_expert

KAIROS = ev.KAIROS


def run_expert(env, args_env, seed):
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args_env)
    enable_mplib_expert(env)
    frames = []

    def frame():
        obs = env.get_obs()
        frames.append(({k: obs["observation"][v]["rgb"] for k, v in ev.CAMERAS.items()},
                       np.asarray(obs["joint_action"]["vector"], dtype=np.float32)))

    env._take_picture = frame  # the expert's own frame hook (every save_freq physics steps)
    ok, info = False, {}
    try:
        info = env.play_once().get("info", {})
        ok = bool(env.plan_success and env.check_success())
    except Exception as e:  # unstable scene, planner error, ...
        print(f"  seed {seed}: expert error {type(e).__name__}: {e}"[:200], flush=True)
    finally:
        env.close_env(clear_cache=True)
    return ok, info, frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="position")
    p.add_argument("--episodes", type=int, default=150, help="expert successes to collect")
    p.add_argument("--seed-start", type=int, default=700000)
    p.add_argument("--out", type=Path, default=Path("data/finetune_raw/expert"))
    a = p.parse_args()
    task = "lift_pot"
    out = KAIROS / a.out
    out.mkdir(parents=True, exist_ok=True)
    ev.base.TASK = task
    args_env = ev.base.load_args() | {"save_freq": 15}
    env = getattr(ev.importlib.import_module(f"envs.{task}"), task)()
    ev.hard_variants.apply(env, a.variant)
    tried_path = out / "tried.json"
    tried = set(json.loads(tried_path.read_text())) if tried_path.exists() else set()
    # the eval's expert cache (step4_eval.expert_check) gets each result too, so stage3_eval.py --record on the same
    # seeds skips the same unsolvable scenes without re-running the expert
    cache_path = KAIROS / "outputs" / "eval" / "expert_cache" / f"{task}_{a.variant}.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    seed = a.seed_start
    for d in out.glob("partial_*"):  # half-written episode from a crash
        shutil.rmtree(d)
    while len(list(out.glob("seed*"))) < a.episodes and seed < a.seed_start + 20 * a.episodes:
        if seed in tried or (out / f"seed{seed}").exists():
            seed += 1
            continue
        ok, info, frames = run_expert(env, args_env, seed)
        ok = ok and len(frames) > 1
        cache[str(seed)] = {"solvable": ok, "info": info, "reason": "" if ok else "expert_failed"}
        cache_path.write_text(json.dumps(cache, indent=1))
        if ok:
            candidates = ev.generate_episode_descriptions(task, [info], 1, seed=seed)[0]["seen"]
            instruction = random.Random(f"{seed}:select").choice(candidates) if candidates else task
            states = np.array([s for _, s in frames])
            tmp = out / f"partial_{seed}"  # not matched by seed* until complete
            tmp.mkdir()
            for k in ev.CAMERAS:
                with imageio.get_writer(tmp / f"{k}.mp4", fps=15, codec="libx264", quality=8, macro_block_size=8,
                                        ffmpeg_params=["-threads", "1"]) as w:
                    for im, _ in frames[:-1]:
                        w.append_data(im[k])
            np.savez(tmp / "meta.npz", state=states[:-1], action=states[1:], instruction=instruction,
                     seen=np.array(candidates or [instruction]))
            tmp.rename(out / f"seed{seed}")
        else:
            tried.add(seed)
            tried_path.write_text(json.dumps(sorted(tried)))
        n = len(list(out.glob("seed*")))
        print(f"  seed {seed}: expert {'ok   ' if ok else 'fail '} {len(frames):3d} frames | {n}/{a.episodes}", flush=True)
        seed += 1
    print(f"== done {len(list(out.glob('seed*')))} episodes in {out}", flush=True)


if __name__ == "__main__":
    main()
