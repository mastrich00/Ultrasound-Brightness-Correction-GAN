"""
Create corrected images from qualitative gain-map exports.

For every folder under the root that contains:
  - bad_input.png
  - gain_map_retinexnet_default.png
  - gain_map_geogainnet.png

this script writes:
  - enhanced_retinexnet_default.png
  - enhanced_geogainnet.png

The gain maps are visualization PNGs in [0, 1], so they are denormalized back to
gain values with:
  gain = gain_min + gain_vis * (gain_max - gain_min)
and applied as:
  enhanced = clip(bad * gain, 0, 1)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


DEFAULT_ROOT = Path("runs_cpu") / "rq2_cpu_fps_benchmark" / "qualitative_gain_maps" / "real"


def _read_gray_u8(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def _write_gray_u8(path: Path, img_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img_u8)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _apply_gain_map_from_vis(
    bad_u8: np.ndarray,
    gain_vis_u8: np.ndarray,
    gain_min: float,
    gain_max: float,
) -> np.ndarray:
    if bad_u8.shape != gain_vis_u8.shape:
        gain_vis_u8 = cv2.resize(
            gain_vis_u8,
            (bad_u8.shape[1], bad_u8.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    bad01 = bad_u8.astype(np.float32) / 255.0
    gain_vis01 = gain_vis_u8.astype(np.float32) / 255.0
    gain = gain_min + gain_vis01 * (gain_max - gain_min)
    enhanced01 = np.clip(bad01 * gain, 0.0, 1.0)
    return np.clip(np.round(enhanced01 * 255.0), 0.0, 255.0).astype(np.uint8)


def _process_folder(
    folder: Path,
    bad_name: str,
    retinex_gain_name: str,
    geogain_gain_name: str,
    retinex_out_name: str,
    geogain_out_name: str,
    gain_min: float,
    gain_max: float,
    overwrite: bool,
) -> Tuple[int, int]:
    bad_path = folder / bad_name
    retinex_gain_path = folder / retinex_gain_name
    geogain_gain_path = folder / geogain_gain_name

    if not (bad_path.exists() and retinex_gain_path.exists() and geogain_gain_path.exists()):
        return (0, 1)

    bad_u8 = _read_gray_u8(bad_path)
    outputs_written = 0

    for gain_path, out_name in (
        (retinex_gain_path, retinex_out_name),
        (geogain_gain_path, geogain_out_name),
    ):
        out_path = folder / out_name
        if out_path.exists() and not overwrite:
            continue
        gain_u8 = _read_gray_u8(gain_path)
        enhanced_u8 = _apply_gain_map_from_vis(
            bad_u8=bad_u8,
            gain_vis_u8=gain_u8,
            gain_min=gain_min,
            gain_max=gain_max,
        )
        _write_gray_u8(out_path, enhanced_u8)
        outputs_written += 1

    return (outputs_written, 0)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Apply exported qualitative gain-map PNGs to bad_input.png recursively."
    )
    ap.add_argument(
        "--root",
        type=str,
        default=str(DEFAULT_ROOT),
        help="Root directory to scan recursively.",
    )
    ap.add_argument("--bad_name", type=str, default="bad_input.png")
    ap.add_argument("--retinex_gain_name", type=str, default="gain_map_retinexnet_default.png")
    ap.add_argument("--geogain_gain_name", type=str, default="gain_map_geogainnet.png")
    ap.add_argument("--retinex_out_name", type=str, default="enhanced_retinexnet_default.png")
    ap.add_argument("--geogain_out_name", type=str, default="enhanced_geogainnet.png")
    ap.add_argument(
        "--gain_min",
        type=float,
        default=0.6,
        help="Lower bound used when gain maps were normalized for visualization.",
    )
    ap.add_argument(
        "--gain_max",
        type=float,
        default=1.6,
        help="Upper bound used when gain maps were normalized for visualization.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output PNGs.",
    )
    ap.add_argument(
        "--max_folders",
        type=int,
        default=0,
        help="Optional limit for processing only the first N folders (0 = no limit).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root}")

    gain_min = float(args.gain_min)
    gain_max = float(args.gain_max)
    if gain_min > gain_max:
        gain_min, gain_max = gain_max, gain_min

    sample_folders = sorted({p.parent for p in root.rglob(args.bad_name)})
    if args.max_folders > 0:
        sample_folders = sample_folders[: int(args.max_folders)]

    outputs_written = 0
    missing_required = 0
    for folder in sample_folders:
        wrote, missing = _process_folder(
            folder=folder,
            bad_name=args.bad_name,
            retinex_gain_name=args.retinex_gain_name,
            geogain_gain_name=args.geogain_gain_name,
            retinex_out_name=args.retinex_out_name,
            geogain_out_name=args.geogain_out_name,
            gain_min=gain_min,
            gain_max=gain_max,
            overwrite=bool(args.overwrite),
        )
        outputs_written += wrote
        missing_required += missing

    print(f"Root: {root}")
    print(f"Folders scanned (with {args.bad_name}): {len(sample_folders)}")
    print(f"Outputs written: {outputs_written}")
    print(f"Folders skipped (missing required gain maps): {missing_required}")


if __name__ == "__main__":
    main()
