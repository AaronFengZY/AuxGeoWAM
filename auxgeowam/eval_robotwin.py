"""Evaluate RoboTwin 2.0 in Clean and Random scenes on one GPU."""

import gc
import hashlib
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import torch
import yaml

from . import Policy, evaluation

PHASES = {"clean": ("demo_clean", "seen"), "random": ("demo_randomized", "unseen")}


def fixed_cases(directory, task, phase):
    path = directory / task / f"_seed_manifest_{phase}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    config, split = PHASES[phase]
    rows = data["episodes"]
    if (
        data["status"] != "complete"
        or data["task_name"] != task
        or data["task_config"] != config
        or data["instruction_type"] != split
        or data["seed"] != 42
        or len(rows) != 100
        or len({row["seed"] for row in rows}) != 100
    ):
        raise ValueError(f"Invalid task or coverage in {path}")
    for i, row in enumerate(rows):
        if (
            row["official_episode_index"] != i
            or not row["expert_filter_passed"]
            or not row["rollout_initialization_passed"]
            or not isinstance(row.get("initial_scene_info"), dict)
            or hashlib.sha256(row["instruction"].encode()).hexdigest() != row["instruction_sha256"]
        ):
            raise ValueError(f"Invalid case {i} in {path}")
    return rows


def expert_case(rt, env, settings, index, seed, split):
    try:
        env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **settings)
        info = env.play_once()
    except rt.UnStableError:
        return None
    finally:
        rt.safe_close_env(env)
    if not env.plan_success or not env.check_success():
        return None
    instruction = rt.build_instruction(settings, info, split, 100, seed)
    if not instruction or instruction == settings["task_name"]:
        raise ValueError(f"Failed to generate instruction for seed {seed}")
    return {"seed": seed, "instruction": instruction}


def rollout(rt, env, settings, index, case, policy):
    env.setup_demo(now_ep_num=index, seed=case["seed"], is_test=True, **settings)
    if "initial_scene_info" in case and env.info != case["initial_scene_info"]:
        raise ValueError(f"Initial scene mismatch for seed {case['seed']}")
    env.set_instruction(instruction=case["instruction"])
    while not rt.is_episode_end(env):
        obs = env.get_obs()
        views = [
            obs["observation"][camera]["rgb"]
            for camera in ("head_camera", "left_camera", "right_camera")
        ]
        actions = policy.predict(views, obs["joint_action"]["vector"], env.get_instruction())
        for i, action in enumerate(actions):
            env.take_action(action, action_type="qpos")
            if rt.is_episode_end(env):
                break
            if i + 1 < len(actions):
                env.get_obs()
    return bool(env.eval_success)


def evaluate(args, rt, policy, tasks):
    for task in tasks:
        for phase in PHASES if args.phase == "both" else [args.phase]:
            config, split = PHASES[phase]
            settings, _ = rt.load_task_args(
                {"task_name": task, "task_config": config, "policy_name": "auxgeowam"}
            )
            if rt.resolve_eval_instruction({}, settings) != split:
                raise ValueError(f"Unexpected instruction split for {config}")
            settings.update(eval_mode=True, eval_video_save_dir=None, render_freq=0)
            cases = fixed_cases(args.manifests, task, phase) if args.manifests else None
            outcomes = []
            start = 100000 * (1 + 42)
            for seed in range(start, start + 10000):
                index = len(outcomes)
                env = rt.class_decorator(task)
                env.suc = env.test_num = 0
                try:
                    if cases is None:
                        case = expert_case(rt, env, deepcopy(settings), index, seed, split)
                        if case is None:
                            continue
                    else:
                        case = cases[index]
                    success = rollout(rt, env, deepcopy(settings), index, case, policy)
                    outcomes.append({"seed": case["seed"], "success": success})
                finally:
                    rt.safe_close_env(env, clear_cache=True)
                    del env
                    gc.collect()
                    torch.cuda.empty_cache()
                if len(outcomes) == args.trials:
                    break
            if len(outcomes) != args.trials:
                raise RuntimeError(f"Not enough accepted seeds for {task}/{phase}")
            yield {
                "task": task,
                "phase": phase,
                "trials": len(outcomes),
                "successes": sum(row["success"] for row in outcomes),
                "selection": "fixed" if cases is not None else "expert",
                "episodes": outcomes,
            }


def main():
    parser = evaluation.parser(__doc__)
    parser.add_argument("--task", required=True, help="Task name or all")
    parser.add_argument("--phase", choices=["clean", "random", "both"], default="both")
    parser.add_argument("--trials", type=int, default=100, help="Episodes per task and phase")
    parser.add_argument("--manifests", type=Path, help="Optional fixed-case manifests/ directory")
    args = parser.parse_args()
    if not 1 <= args.trials <= 100:
        parser.error("--trials must be between 1 and 100")
    root = args.root.resolve()
    config = root / "env_cfg/eval/all_tasks.yml"
    tasks = yaml.safe_load(config.read_text(encoding="utf-8"))["tasks"]
    if len(tasks) != 50 or len(set(tasks)) != 50:
        parser.error("Expected the 50 distinct tasks from the pinned RoboTwin checkout")
    if args.task != "all":
        if args.task not in tasks:
            parser.error(f"Unknown RoboTwin task: {args.task}")
        tasks = [args.task]
    if args.manifests:
        args.manifests = args.manifests.resolve(strict=True)
    policy = Policy("robotwin", args.checkpoint, args.stats)

    # RoboTwin resolves embodiment and object paths relative to its checkout.
    sys.path.insert(0, str(root))
    os.chdir(root)
    from scripts import eval_policy_xpolicylab as rt

    evaluation.report("robotwin", args, evaluate(args, rt, policy, tasks), "phase")


if __name__ == "__main__":
    main()
