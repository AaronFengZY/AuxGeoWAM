"""Predict one action chunk from raw simulator images and a state vector."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .evaluation import new_output
from .policy import Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["libero", "libero-plus", "robotwin"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument(
        "--images", nargs="+", required=True, help="Raw RGB views in simulator order"
    )
    parser.add_argument("--state", nargs="+", type=float, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output", type=new_output, default="actions.npy")
    args = parser.parse_args()

    cameras, dim = (3, 14) if args.benchmark == "robotwin" else (2, 8)
    if len(args.images) != cameras or len(args.state) != dim:
        parser.error(f"{args.benchmark} requires {cameras} images and {dim} state values")
    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB")))
    policy = Policy(args.benchmark, args.checkpoint, args.stats)
    actions = policy.predict(images, args.state, args.instruction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.save(stream, actions, allow_pickle=False)
    print(f"Saved {actions.shape} actions to {args.output}")


if __name__ == "__main__":
    main()
