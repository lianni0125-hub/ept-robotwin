"""Run one policy on a selected list of RoboTwin seeds in a fresh directory."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import clean, randomized


class ActionPort:
    """Expose RGB, measured end-effector state, commands and termination only."""

    def __init__(self, task, done):
        self._task = task
        self._done = done

    def get_obs(self):
        r = self._task.get_obs()
        return {
            "observation": {
                k: {"rgb": v["rgb"]}
                for k, v in r["observation"].items()
                if k in ("head_camera", "left_camera", "right_camera")
            },
            "endpose": {
                k: r["endpose"][k]
                for k in (
                    "left_endpose",
                    "right_endpose",
                    "left_gripper",
                    "right_gripper",
                )
            },
        }

    @property
    def take_action_cnt(self):
        return self._task.take_action_cnt

    def done(self):
        return self._done(self._task)

    def take_action(self, cmd, action_type):
        if not self.done():
            previous = self.take_action_cnt
            self._task.take_action(cmd, action_type=action_type)
            if self.take_action_cnt <= previous and not self.done():
                raise RuntimeError("Simulator made no progress")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin", type=Path, required=True)
    parser.add_argument("--policy", choices=["clean", "randomized"], required=True)
    parser.add_argument(
        "--environment", choices=["demo_clean", "demo_randomized"], required=True
    )
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seeds = json.loads(args.seeds.read_text())
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(x) is not int or x < 100000 for x in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        parser.error("expected distinct evaluation seeds >= 100000")
    out = args.out.resolve()
    root = args.robotwin.resolve(strict=True)
    sys.path[:0] = [str(root), str(root / "scripts")]
    os.chdir(root)
    from scripts.eval_policy_xpolicylab import (
        class_decorator,
        is_episode_end,
        load_task_args,
        safe_close_env,
    )

    out.mkdir(parents=True, exist_ok=False)
    driver = clean if args.policy == "clean" else randomized
    for seed in seeds:
        config, _ = load_task_args(
            {
                "task_name": "place_empty_cup",
                "task_config": args.environment,
                "policy_name": "pixel_code_policy_ept",
                "ckpt_setting": "official_release_40cc4d5",
            }
        )
        config.update(
            eval_mode=True,
            render_freq=0,
            eval_video_log=False,
            collect_data=False,
            save_data=False,
        )
        env = class_decorator("place_empty_cup")
        row = {"seed": seed, "policy": args.policy, "environment": args.environment}
        try:
            env.setup_demo(now_ep_num=seed - 100000, seed=seed, is_test=True, **config)
            if env.step_lim != 500:
                raise RuntimeError("Unexpected task budget")
            record = {"trace": [], "transfer": []}
            try:
                row["status"] = driver.dispatch(ActionPort(env, is_episode_end), record)
                row["success"] = bool(env.eval_success)
            except Exception as exc:
                row.update(
                    status="execution_error", error=type(exc).__name__, success=False
                )
                raise
            finally:
                row["steps"] = int(env.take_action_cnt)
                (out / f"{seed}.json").write_text(json.dumps(row) + "\n")
        finally:
            safe_close_env(env, clear_cache=True)


if __name__ == "__main__":
    main()
