"""Run closed-loop LIBERO or LIBERO-Plus evaluation on one GPU."""

import io
import json
import math
import os
import random
import sys
import tempfile
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from . import Policy, evaluation

PLUS_COUNTS = {
    "libero_spatial": 2402,
    "libero_object": 2518,
    "libero_goal": 2591,
    "libero_10": 2519,
}


def state_vector(obs):
    quat = obs["robot0_eef_quat"]
    w = float(np.clip(quat[3], -1, 1))
    sine = math.sqrt(1 - w * w)
    axis_angle = quat[:3] * 2 * math.acos(w) / sine if sine else np.zeros(3)
    return np.concatenate([obs["robot0_eef_pos"], axis_angle, obs["robot0_gripper_qpos"]])


def rollout(env, policy, instruction, initial_state, limit):
    env.reset()
    env.set_init_state(initial_state)
    for _ in range(30):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    for start in range(0, limit, 10):
        images = [obs["agentview_image"], obs["robot0_eye_in_hand_image"]]
        actions = policy.predict(images, state_vector(obs), instruction)
        for action in actions[: min(10, limit - start)]:
            obs, _, done, _ = env.step(action.tolist())
            if done:
                return True
    return False


def load_simulator(root, config_dir, plus):
    package = root / "libero/libero"
    paths = {
        "benchmark_root": package,
        "bddl_files": package / "bddl_files",
        "init_states": package / "init_files",
        "assets": package / "assets",
        "datasets": root / "datasets",
    }
    if not paths["assets"].is_dir():
        raise FileNotFoundError(f"Missing simulator assets: {paths['assets']}")
    # The two simulators share the same Python package and default user config.
    os.environ["LIBERO_CONFIG_PATH"] = config_dir
    (Path(config_dir) / "config.yaml").write_text(
        yaml.safe_dump({k: str(v) for k, v in paths.items()})
    )
    sys.path.insert(0, str(root))
    from libero.libero import benchmark
    from libero.libero.envs import env_wrapper

    if not Path(benchmark.__file__).resolve().is_relative_to(package):
        raise RuntimeError("A different LIBERO installation is shadowing --root")
    classification = package / "benchmark/task_classification.json"
    if plus != classification.is_file():
        raise ValueError("The selected benchmark does not match the simulator checkout")
    if plus:
        # The pinned Plus fog implementation otherwise generates only a 256x256 map.
        env_wrapper.plasma_fractal = partial(env_wrapper.plasma_fractal, mapsize=512)
        categories = json.loads(classification.read_text(encoding="utf-8"))
    else:
        categories = None
    return benchmark.get_benchmark_dict(), env_wrapper.OffScreenRenderEnv, categories


def evaluate(args, policy, suites, make_env, categories):
    plus = categories is not None
    resolution = 512 if plus else 256
    trials = args.trials or (1 if plus else 50)
    for name in PLUS_COUNTS if args.suite == "all" else [args.suite]:
        # Plus prints every variant index when constructing a suite.
        with redirect_stdout(io.StringIO()):
            suite = suites[name](task_order_index=0)
        if suite.n_tasks != (PLUS_COUNTS[name] if plus else 10):
            raise ValueError(f"Unexpected number of tasks in {name}: {suite.n_tasks}")
        indices = range(suite.n_tasks) if args.task_id is None else [args.task_id]
        for index in indices:
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            task = suite.get_task(index)
            row = {"suite": name, "task": task.name, "task_id": index, "trials": trials}
            if plus:
                variant = categories[name][index]
                if variant["id"] != index + 1 or variant["name"] != task.name:
                    raise ValueError(f"Task classification mismatch: {name}/{index}")
                row["category"] = variant["category"]
            # Official initial states contain NumPy arrays, not policy weights.
            with torch.serialization.safe_globals(
                [
                    np.core.multiarray._reconstruct,
                    np.ndarray,
                    np.dtype,
                    np.dtypes.Float32DType,
                    np.dtypes.Float64DType,
                ]
            ):
                states = suite.get_task_init_states(index)
            if len(states) < trials:
                raise ValueError(f"Not enough initial states for {task.name}")
            bddl = args.root / "libero/libero/bddl_files" / task.problem_folder / task.bddl_file
            env = make_env(
                bddl_file_name=str(bddl), camera_heights=resolution, camera_widths=resolution
            )
            try:
                env.seed(42)
                limit = 700 if name == "libero_10" else 400
                row["successes"] = sum(
                    rollout(env, policy, task.language, states[i], limit) for i in range(trials)
                )
            finally:
                env.close()
            yield row


def main():
    parser = evaluation.parser(__doc__)
    parser.add_argument("--benchmark", choices=["libero", "libero-plus"], required=True)
    parser.add_argument("--suite", choices=["all", *PLUS_COUNTS], default="all")
    parser.add_argument("--task-id", type=int, help="Zero-based index within one suite")
    parser.add_argument("--trials", type=int, help="Per task: 50 for LIBERO, 1 for Plus")
    args = parser.parse_args()
    plus = args.benchmark == "libero-plus"
    if args.task_id is not None:
        if args.suite == "all" or not 0 <= args.task_id < (PLUS_COUNTS[args.suite] if plus else 10):
            parser.error("--task-id requires a single suite and a valid zero-based task index")
    if args.trials is not None and not 1 <= args.trials <= (1 if plus else 50):
        parser.error("Use 1 trial for Plus or 1 to 50 trials for standard LIBERO")
    args.root = args.root.resolve()
    with tempfile.TemporaryDirectory() as config_dir:
        simulator = load_simulator(args.root, config_dir, plus)
        policy = Policy(args.benchmark, args.checkpoint, args.stats)
        rows = evaluate(args, policy, *simulator)
        evaluation.report(args.benchmark, args, rows, "category" if plus else "suite")


if __name__ == "__main__":
    main()
