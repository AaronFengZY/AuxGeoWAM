# AuxGeoWAM: Auxiliary Geometry Denoising for World Action Models

**AuxGeoWAM uses 3D geometry during training without requiring depth at inference.**
An auxiliary diffusion transformer learns to denoise current and future XYZ point maps from video features.
The video and action streams never read geometry tokens, so we can remove the geometry branch at deployment without changing the policy's inputs or inference procedure.

## Release Status

- ✅ [Paper on arXiv](https://arxiv.org/abs/2612.21728)
- ✅ [Inference code](#inference) and [closed-loop evaluation](docs/evaluation.md)
- ✅ [LIBERO checkpoint on Hugging Face](https://huggingface.co/AaronFengZY24/AuxGeoWAM/tree/main/LIBERO)
- ✅ [RoboTwin checkpoint on Hugging Face](https://huggingface.co/AaronFengZY24/AuxGeoWAM/tree/main/RoboTwin)
- ✅ [RoboTwin-Clean checkpoint on Hugging Face](https://huggingface.co/AaronFengZY24/AuxGeoWAM/tree/main/RoboTwin-Clean)
- ✅ [Training data on Hugging Face](https://huggingface.co/datasets/AaronFengZY24/AuxGeoWAM)

## Setup

This repository covers the **simulation policies** for LIBERO, LIBERO-Plus, and RoboTwin 2.0.
Use Linux, Python 3.10, and an NVIDIA GPU with BF16 support (40 GB recommended).
Run the commands from the repository root. For RoboTwin, use the [separate simulator environment](docs/evaluation.md#robotwin-20) instead.

```bash
conda create -n auxgeowam python=3.10 -y
conda activate auxgeowam
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps git+https://github.com/yuantianyuan01/FastWAM.git@45d8e1458921d83f8ad6cf9ce993d371208dabd0
```

We use the public [Fast-WAM-Joint backbone](https://github.com/yuantianyuan01/FastWAM) as an external dependency.
`--no-deps` skips its full development environment. No private FastWAM checkout is needed.

### Model files

Download the shared Wan VAE, text encoder, and tokenizer once:

```bash
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
huggingface-cli download DiffSynth-Studio/Wan-Series-Converted-Safetensors \
  Wan2.2_VAE.safetensors models_t5_umt5-xxl-enc-bf16.safetensors \
  --revision e16328edc981db4ae168f190937cb02d84c14ba0 \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/DiffSynth-Studio/Wan-Series-Converted-Safetensors"
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --include 'google/umt5-xxl/*' \
  --revision 37ec512624d61f7aa208f7ea8140a131f93afc9a \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.1-T2V-1.3B"
```

Download `policy.pt` and `dataset_stats.json` from the same Hugging Face folder.
Save both files in the corresponding local directory below.

| Benchmark | Hugging Face | Local directory |
| --- | --- | --- |
| LIBERO and LIBERO-Plus | [LIBERO](https://huggingface.co/AaronFengZY24/AuxGeoWAM/tree/main/LIBERO) | `checkpoints/libero/` |
| RoboTwin 2.0 | [RoboTwin](https://huggingface.co/AaronFengZY24/AuxGeoWAM/tree/main/RoboTwin) | `checkpoints/robotwin/` |
| RoboTwin 2.0 (Clean-to-Random) | [RoboTwin-Clean](https://huggingface.co/AaronFengZY24/AuxGeoWAM/tree/main/RoboTwin-Clean) | `checkpoints/robotwin-clean/` |

## Inference

Predict a single chunk of 32 actions from raw simulator RGB images, robot state, and a language instruction:

```bash
python -m auxgeowam --benchmark libero \
  --checkpoint checkpoints/libero/policy.pt --stats checkpoints/libero/dataset_stats.json \
  --images agentview.png wrist.png --state 0.1 0.0 0.2 0.0 0.0 0.0 0.04 -0.04 \
  --instruction "Pick up the black bowl and place it on the plate" \
  --output results/actions.npy
```

For repeated calls, load the policy once:

```python
from auxgeowam import Policy

policy = Policy("libero", "checkpoints/libero/policy.pt", "checkpoints/libero/dataset_stats.json")
actions = policy.predict([agentview_rgb, wrist_rgb], state, instruction)
```

Pass unmodified `uint8` RGB arrays in `(H, W, 3)` format. The policy handles image
orientation, resizing, state normalization, and conversion back to simulator actions.

| Benchmark | Camera order | State | Output |
| --- | --- | --- | --- |
| LIBERO / LIBERO-Plus | Agent, wrist | XYZ, axis-angle, two gripper positions | `32 × 7` delta pose and gripper |
| RoboTwin 2.0 | Head, left wrist, right wrist | `joint_action["vector"]` | `32 × 14` absolute joint and gripper targets |

See the [evaluation guide](docs/evaluation.md) for simulator installation, single-task examples, and full benchmark commands.

## Training data

The demonstrations use LeRobot v2.1. Each optional `depths/` archive contains
HDF5 files with ground-truth depth and camera calibration for each episode.
You do not need the training data for inference.

| Dataset | Episodes | Cameras | Resolution (H × W) | Depth |
| --- | ---: | ---: | --- | --- |
| [LIBERO](https://huggingface.co/datasets/AaronFengZY24/AuxGeoWAM/tree/main/LIBERO) | 1,995 | 2 | 512 × 512 | float32, metres |
| [RoboTwin 2.0](https://huggingface.co/datasets/AaronFengZY24/AuxGeoWAM/tree/main/RoboTwin) | 27,500 | 3 | 240 × 320 | uint16, millimetres |

See the dataset card for [download and extraction instructions](https://huggingface.co/datasets/AaronFengZY24/AuxGeoWAM#download-and-extract)
and [camera conventions and frame alignment](https://huggingface.co/datasets/AaronFengZY24/AuxGeoWAM#geometry-and-frame-alignment).

## Citation

```bibtex
@article{feng2026auxgeowam,
  title   = {{AuxGeoWAM}: Auxiliary Geometry Denoising for World Action Models},
  author  = {Feng, ZhiYuan and Liu, Zhenhua and Deng, Yu and Xiang, Jianfeng
             and Xu, Sicheng and Li, Qixiu and Ye, Sen and Yuan, Chengbo
             and Lv, Zelong and Luo, Lin and Yang, Jiaolong and Guo, Baining},
  journal = {arXiv preprint arXiv:2612.21728},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.21728}
}
```
