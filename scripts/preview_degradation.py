"""
Preview synthetic degradation.

Saves side-by-side PNGs for quick visual checks, plus per-step panels.

Examples:
  # Sample 12 random frames from train split and preview:
  python scripts/preview_degradation.py --cfg config/default.yaml \
    --data_root data/derived --split train --num 12 --out_dir previews/frames

  # Preview windows, degrading the center frame, show neighbors and steps:
  python scripts/preview_degradation.py --cfg config/default.yaml \
    --data_root data/derived --split val --mode window --num 6 --out_dir previews/windows
"""

import argparse
import glob
import json
import os
import random
import sys

import numpy as np
import cv2
import yaml
import torch
import imageio.v3 as iio

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(FILE_DIR)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from utils.ops import to_float01
from datasets.degrade import sample_degrade_params, degrade_steps

# Fixed order of degradation stages shown in preview panels.
STEP_ORDER = [
    "orig",
    "gain",
    "tgc",
    "gamma",
    "clip",
    "speckle",
    "vignette",
    "quant",
    "final",
]


def to_uint8(x01):
    """Convert [0,1] float image to uint8 grayscale."""
    x = (x01.clip(0, 1) * 255.0).round().astype(np.uint8)
    return x


def read_gray_float(path, H=None, W=None):
    """Load grayscale PNG as [1,H,W] float32 in [0,1], with optional resize."""
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise RuntimeError(f"fail read {path}")
    if H is not None and W is not None:
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(im).unsqueeze(0)  # [1,H,W] uint8
    return to_float01(t).numpy()  # [1,H,W] float32


def hstack(*arrs):
    return np.concatenate(arrs, axis=1)


def add_gray_label(img_u8, text):
    """Render a small top-left label and return grayscale image."""
    lbl = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    cv2.putText(
        lbl,
        text,
        (5, 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(lbl, cv2.COLOR_BGR2GRAY)


def tile_grid(images, cols):
    """images: list of [H,W] uint8. Returns a single tiled [H*,W*]."""
    if len(images) == 0:
        return None
    H, W = images[0].shape
    rows = int(np.ceil(len(images) / cols))
    grid = np.zeros((rows * H, cols * W), dtype=np.uint8)
    for i, img in enumerate(images):
        r = i // cols
        c = i % cols
        grid[r * H : (r + 1) * H, c * W : (c + 1) * W] = img
    return grid


def build_step_grid(steps, names):
    """Create a labeled 3-column grid from intermediate degradation tensors."""
    labeled = []
    for name in names:
        img = to_uint8(steps[name].numpy()[0])
        labeled.append(add_gray_label(img, name))
    return tile_grid(labeled, cols=3)


def write_params_json(path, params):
    """Persist sampled degradation settings for reproducibility."""
    with open(path, "w") as f:
        json.dump(params, f, indent=2)


def preview_frames(cfg, data_root, split, num, out_dir, seed):
    # Randomly sample single frames and visualize clean/degraded outputs.
    rng = random.Random(seed)
    paths = sorted(
        glob.glob(
            os.path.join(data_root, "frames", split, "**", "*.png"), recursive=True
        )
    )
    if len(paths) == 0:
        raise RuntimeError("No frames found. Run prepare_from_videos.py first.")
    os.makedirs(out_dir, exist_ok=True)

    H, W = cfg["data"]["height"], cfg["data"]["width"]
    for n in range(num):
        p = rng.choice(paths)
        clean = read_gray_float(p, H, W)  # [1,H,W] float
        params = sample_degrade_params(cfg["degrade"], rng=rng.random())
        steps = degrade_steps(torch.from_numpy(clean), params)
        good = to_uint8(clean[0])  # [H,W]
        bad = to_uint8(steps["final"].numpy()[0])

        # Save clean-vs-degraded pair.
        side = hstack(good, bad)
        iio.imwrite(os.path.join(out_dir, f"pair_{n:03d}.png"), side)

        # Save intermediate degradation stages.
        grid = build_step_grid(steps, STEP_ORDER)
        iio.imwrite(os.path.join(out_dir, f"steps_{n:03d}.png"), grid)

        write_params_json(os.path.join(out_dir, f"params_{n:03d}.json"), params)
        print(f"wrote {p} -> pair_{n:03d}.png, steps_{n:03d}.png")


def preview_windows(cfg, data_root, split, num, out_dir, seed):
    # Randomly sample temporal windows and degrade only the center frame.
    rng = random.Random(seed)
    seq_dirs = sorted(glob.glob(os.path.join(data_root, "windows", split, "*", "*")))
    if len(seq_dirs) == 0:
        raise RuntimeError("No windows found. Run prepare_from_videos.py first.")
    os.makedirs(out_dir, exist_ok=True)

    H, W = cfg["data"]["height"], cfg["data"]["width"]
    win = cfg["data"]["win"]
    for n in range(num):
        sd = rng.choice(seq_dirs)
        fps = sorted(glob.glob(os.path.join(sd, "f*.png")))
        if len(fps) != win:
            continue
        imgs = [read_gray_float(p, H, W) for p in fps]  # list [1,H,W]
        center = win // 2
        params = sample_degrade_params(cfg["degrade"], rng=rng.random())
        steps = degrade_steps(torch.from_numpy(imgs[center]), params)

        # Show all neighboring frames with labels for context.
        neighbors = [to_uint8(im[0]) for im in imgs]
        neighbors_labeled = []
        for i, im in enumerate(neighbors):
            tag = f"f{i:02d}" + (" (CLEAN)" if i != center else " (CENTER CLEAN)")
            neighbors_labeled.append(add_gray_label(im, tag))
        grid_neighbors = tile_grid(neighbors_labeled, cols=win)
        iio.imwrite(
            os.path.join(out_dir, f"window_{n:03d}_neighbors.png"), grid_neighbors
        )

        clean_c = to_uint8(imgs[center][0])
        bad_c = to_uint8(steps["final"].numpy()[0])
        pair = hstack(clean_c, bad_c)
        iio.imwrite(os.path.join(out_dir, f"window_{n:03d}_center_pair.png"), pair)

        # Save intermediate degradation stages for center frame.
        grid = build_step_grid(steps, STEP_ORDER)
        iio.imwrite(os.path.join(out_dir, f"window_{n:03d}_steps.png"), grid)

        write_params_json(os.path.join(out_dir, f"window_{n:03d}_params.json"), params)
        print(f"wrote {sd} -> window_{n:03d}_*.png")


def main():
    # CLI entrypoint for quick visual inspection of synthetic degradation.
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, default="config/default.yaml")
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--split", type=str, default="val", choices=["train", "val"])
    ap.add_argument("--mode", type=str, default="frame", choices=["frame", "window"])
    ap.add_argument("--num", type=int, default=8)
    ap.add_argument("--out_dir", type=str, default="previews")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)

    if args.mode == "frame":
        preview_frames(
            cfg, args.data_root, args.split, args.num, args.out_dir, args.seed
        )
    else:
        preview_windows(
            cfg, args.data_root, args.split, args.num, args.out_dir, args.seed
        )


if __name__ == "__main__":
    main()
