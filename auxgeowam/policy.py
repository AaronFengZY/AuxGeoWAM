"""RGB and proprioception to simulator actions, without the geometry branch."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _backbone(action_dim, state_dim, device):
    from fastwam.models.wan22.fastwam_joint import FastWAMJoint

    root = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", "checkpoints"))
    wan = root / "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
    tokenizer = root / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    for path in (
        wan / "Wan2.2_VAE.safetensors",
        wan / "models_t5_umt5-xxl-enc-bf16.safetensors",
        tokenizer / "tokenizer.json",
        tokenizer / "tokenizer_config.json",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Wan component: {path}. See the README.")

    shared = dict(
        action_dim=action_dim,
        text_dim=4096,
        freq_dim=256,
        eps=1e-6,
        num_layers=30,
        num_heads=24,
        attn_head_dim=128,
    )
    return FastWAMJoint.from_wan22_pretrained(
        device=device,
        torch_dtype=torch.bfloat16,
        tokenizer_max_len=128,
        proprio_dim=state_dim,
        skip_dit_load_from_pretrain=True,
        mot_checkpoint_mixed_attn=False,
        video_dit_config=dict(
            **shared,
            hidden_dim=3072,
            ffn_dim=14336,
            in_dim=48,
            out_dim=48,
            patch_size=(1, 2, 2),
            has_image_input=False,
            seperated_timestep=True,
            fuse_vae_embedding_in_latents=True,
            video_attention_mask_mode="first_frame_causal",
            action_conditioned=False,
            action_group_causal_mask_mode="group_diagonal",
        ),
        action_dit_config=dict(**shared, hidden_dim=1024, ffn_dim=4096),
    )


def _normalization(stats, dim, robotwin):
    def vector(name):
        value = torch.as_tensor(stats[f"global_{name}"], dtype=torch.float32)
        if value.shape != (dim,) or not torch.isfinite(value).all():
            raise ValueError(f"Expected {dim} finite values for global_{name}")
        return value

    if robotwin:
        std = vector("std")
        if (std < 0).any():
            raise ValueError("Negative standard deviation")
        return 1 / (std + 1e-8), -vector("mean") / (std + 1e-8)
    low = vector("min")
    width = vector("max") - low
    if (width < 0).any():
        raise ValueError("Invalid normalization range")
    constant = width < 1e-4
    scale = 2 / width.masked_fill(constant, 2)
    return scale, torch.where(constant, -low, -1 - scale * low)


def _resize(rgb, size):
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a uint8 RGB array with shape (height, width, 3)")
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))


def _canvas(images, robotwin):
    if robotwin:
        head, left, right = images
        wrists = np.hstack([_resize(view, (160, 128)) for view in (left, right)])
        return np.vstack([_resize(head, (320, 256)), wrists])
    agent, wrist = images
    if any(view.shape[0] != view.shape[1] for view in (agent, wrist)):
        raise ValueError("LIBERO expects square, unrotated simulator frames")
    return np.hstack([_resize(view[::-1, ::-1], (224, 224)) for view in (agent, wrist)])


class Policy:
    """One LIBERO (including Plus) or RoboTwin policy on one BF16 CUDA device."""

    def __init__(self, benchmark, checkpoint, stats, *, device="cuda", seed=42):
        if benchmark not in ("libero", "libero-plus", "robotwin"):
            raise ValueError(f"Unknown benchmark: {benchmark}")
        self.robotwin = benchmark == "robotwin"
        self.state_dim, self.action_dim = (14, 14) if self.robotwin else (8, 7)
        self.seed = seed
        fields = json.loads(Path(stats).read_text(encoding="utf-8"))
        self.state_norm = _normalization(fields["state"]["default"], self.state_dim, self.robotwin)
        self.action_norm = _normalization(
            fields["action"]["default"], self.action_dim, self.robotwin
        )

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if payload["proprio_encoder"]["weight"].shape != (4096, self.state_dim):
            raise ValueError("Checkpoint state dimension does not match the benchmark")
        # Full checkpoints may also contain the auxiliary expert. No other keys are optional.
        weights = {
            k: v for k, v in payload["mot"].items() if not k.startswith("mixtures.geometry.")
        }
        self.model = _backbone(self.action_dim, self.state_dim, device)
        self.model.mot.load_state_dict(weights, strict=True)
        self.model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, images, state, instruction):
        """Return a (32, action_dim) float32 NumPy array in simulator units."""
        if not instruction.strip():
            raise ValueError("An instruction is required")
        state = torch.as_tensor(state, dtype=torch.float32)
        if state.shape != (self.state_dim,) or not torch.isfinite(state).all():
            raise ValueError(f"Expected a finite state vector of length {self.state_dim}")
        scale, offset = self.state_norm
        proprio = (state * scale + offset).clamp(-5, 5)
        rgb = torch.from_numpy(_canvas(images, self.robotwin)).permute(2, 0, 1).unsqueeze(0)
        rgb = rgb.to(device=self.model.device, dtype=self.model.torch_dtype)
        prediction = self.model.infer_action(
            prompt=f"A video recorded from a robot's point of view executing the following instruction: {instruction}",
            input_image=rgb * (2.0 / 255.0) - 1.0,
            proprio=proprio,
            action_horizon=32,
            num_video_frames=9,
            num_inference_steps=10,
            sigma_shift=5.0,
            seed=self.seed,
            rand_device="cpu",
        )
        action = prediction["action"].float().cpu()
        if action.shape != (32, self.action_dim):
            raise ValueError(f"Unexpected action shape: {action.shape}")
        scale, offset = self.action_norm
        actions = ((action - offset) / scale).numpy()
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite action prediction")
        if not self.robotwin:
            actions[:, -1] = np.sign(1 - 2 * actions[:, -1])
        return actions
