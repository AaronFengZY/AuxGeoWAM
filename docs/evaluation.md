# Closed-loop evaluation

Run from the AuxGeoWAM repository root. The examples use a single GPU and a
local policy checkpoint with matching action and state statistics. Both policies
predict 32 actions using 10 denoising steps and CPU noise seed 42.
Use a new `--output` path for each run, or omit it to print the results only.

## LIBERO and LIBERO-Plus

Start with the [inference environment and model files](../README.md#setup).
Install the EGL runtime, Mesa OpenGL libraries, and ImageMagick's MagickWand
library (on Ubuntu: `libegl1 libgl1 libmagickwand-dev`). Use separate simulator
checkouts because both projects provide a package named `libero`.
The evaluator imports the chosen checkout directly and uses a temporary
configuration instead of changing `~/.libero`.

```bash
conda activate auxgeowam
python -m pip install -r requirements-libero.txt
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_ROOT="$HOME/simulators/LIBERO"
export PLUS_ROOT="$HOME/simulators/LIBERO-plus"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_ROOT"
git -C "$LIBERO_ROOT" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
git clone https://github.com/sylvestf/LIBERO-plus.git "$PLUS_ROOT"
git -C "$PLUS_ROOT" checkout 4976dc30028e805ff8094b55501d532c48fec182
```

Standard LIBERO includes its assets. For Plus, download the [official asset archive](https://huggingface.co/datasets/Sylvest/LIBERO-plus)
and place its **inner** `assets` directory at `$PLUS_ROOT/libero/libero/assets`.
The archive contains additional parent directories.

```bash
huggingface-cli download Sylvest/LIBERO-plus assets.zip --repo-type dataset \
  --revision dd2bd61b7d9a6fef1abc52d606e983b41886a149 --local-dir "$PLUS_ROOT"
unzip -q "$PLUS_ROOT/assets.zip" -d "$PLUS_ROOT/unpacked"
```

After moving the inner `assets` directory, run one trial of a selected task:

```bash
python -m auxgeowam.eval_libero --benchmark libero --root "$LIBERO_ROOT" \
  --checkpoint checkpoints/libero/policy.pt --stats checkpoints/libero/dataset_stats.json \
  --suite libero_spatial --task-id 0 --trials 1 --output results/libero-smoke.json

python -m auxgeowam.eval_libero --benchmark libero-plus --root "$PLUS_ROOT" \
  --checkpoint checkpoints/libero/policy.pt --stats checkpoints/libero/dataset_stats.json \
  --suite libero_spatial --task-id 0 --output results/plus-smoke.json
```

Remove `--suite`, `--task-id`, and `--trials` for a full run. The four suites are
`libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`. Task IDs are
zero-based and specific to the selected benchmark and suite.

| Benchmark | Render size per camera | Trials | Metrics |
| --- | --- | --- | --- |
| LIBERO | 256 × 256 | 40 tasks × 50 | Overall and per-suite success |
| LIBERO-Plus | 512 × 512 | 10,030 variants × 1 | Overall, per-category success, and Macro7 |

The policy resizes each view to 224 × 224, waits 30 simulator steps for the
scene to settle, and replans every 10 actions. The limit is 400 actions, or 700
for `libero_10`. Plus uses a 512 × 512 fog map to match the render resolution.
`overall.percent` weights every trial equally. `macro7_percent` weights each
perturbation category equally and is only reported when all seven are present.

## RoboTwin 2.0

Use a separate environment because the simulator's cuRobo extensions are built
against a specific PyTorch and CUDA version. The following setup targets Python
3.10, PyTorch 2.4.1, and CUDA 12.4. A matching CUDA toolkit, a C++ compiler, and
an NVIDIA Vulkan driver are required.

```bash
conda create -n auxgeowam-rt python=3.10 -y
conda activate auxgeowam-rt
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
export ROBOTWIN_ROOT="$HOME/simulators/RoboTwin"
git clone https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN_ROOT"
git -C "$ROBOTWIN_ROOT" checkout ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
git -C "$ROBOTWIN_ROOT" submodule update --init --recursive
```

Follow the [RoboTwin installation guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)
at the pinned checkout. Its installer applies the SAPIEN and MPLib adjustments
and builds cuRobo v0.7.8. The evaluator runs the policy locally; a policy server
is not needed. Install the inference dependencies **after** simulator setup,
then point to the same [Wan files](../README.md#model-files).

```bash
(cd "$ROBOTWIN_ROOT" && bash scripts/_install.sh && bash scripts/_download_assets.sh)
python -m pip install -r requirements-robotwin.txt
python -m pip install --no-deps git+https://github.com/yuantianyuan01/FastWAM.git@45d8e1458921d83f8ad6cf9ce993d371208dabd0
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
export SAPIEN_HEADLESS=1
python -m auxgeowam.eval_robotwin --root "$ROBOTWIN_ROOT" \
  --checkpoint checkpoints/robotwin/policy.pt --stats checkpoints/robotwin/dataset_stats.json \
  --task adjust_bottle --phase clean --trials 1 --output results/robotwin-smoke.json
```

For Full50, use `--task all --phase both --trials 100` (5,000 Clean and 5,000
Random trials). The policy executes up to 32 actions per observation. Clean
uses `demo_clean` with seen instructions; Random uses `demo_randomized` with
unseen instructions.

### Clean-to-Random

The [RoboTwin-Clean checkpoint](https://huggingface.co/AaronFengZY24/AuxGeoWAM/tree/main/RoboTwin-Clean)
uses only Clean demonstrations. Evaluate it on both conditions with its own
`dataset_stats.json`, not the one from `RoboTwin/`:

```bash
python -m auxgeowam.eval_robotwin --root "$ROBOTWIN_ROOT" \
  --checkpoint checkpoints/robotwin-clean/policy.pt \
  --stats checkpoints/robotwin-clean/dataset_stats.json \
  --task all --phase both --trials 100 --output results/robotwin-clean.json
```

### Scene selection

By default the simulator checks candidate scenes with its expert, starting at
4,300,000 for each task and phase. Accepted scenes can vary with simulator and
planner versions. To replay an existing fixed bank, pass `--manifests /path/to/manifests`
with `<task>/_seed_manifest_clean.json` and `<task>/_seed_manifest_random.json`
for the requested phases. This mode uses the saved seeds and instructions and
checks the initial scene instead of reselecting episodes. No fixed bank is
bundled. Compare policies using the same bank and runtime.
