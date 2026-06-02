"""
Export presentation-ready triplets for EchoNet degradation examples.

Each example is rendered as:
  [Bad Input] [Ground Truth Gain] [Good Input]

By default, this script looks for windows under:
  <data_root>/derived/windows/<split>/...
or:
  <data_root>/windows/<split>/...

Examples:
  python scripts/export_echonet_bad_gain_good.py \
    --data_root data/echonet_clips_14_03 \
    --split val \
    --num 12 \
    --selection largest_diff \
    --out_dir previews/echonet_14_03_triplets

  python scripts/export_echonet_bad_gain_good.py \
    --data_root data/echonet_clips_14_03 \
    --gain_mode correction \
    --num 8
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class SequencePaths:
    video_id: str
    seq_name: str
    frame_name: str
    bad_frame_path: str
    good_frame_path: str
    gt_path: str


@dataclass
class PreparedSample:
    paths: SequencePaths
    bad_u8: np.ndarray  # [H,W], uint8
    good_u8: np.ndarray  # [H,W], uint8
    gain: np.ndarray  # [H,W], float32
    score: float


def _resolve_windows_root(data_root: str) -> str:
    """Locate the prepared windows folder layout under the given dataset root."""
    candidates = [
        os.path.join(data_root, "windows"),
        os.path.join(data_root, "derived", "windows"),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError(
        f"Could not find windows directory under '{data_root}'. "
        "Expected either '<data_root>/windows' or '<data_root>/derived/windows'."
    )


def _read_gray_u8(path: str) -> np.ndarray:
    """Read a grayscale PNG/JPG as uint8 and fail loudly on bad paths/files."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def _find_center_shared_frame(bad_seq_dir: str, good_seq_dir: str) -> Tuple[str, str, str]:
    """Pick the middle shared frame-name so bad/good always reference the same time point."""
    bad_frames = sorted(glob.glob(os.path.join(bad_seq_dir, "f*.png")))
    good_frames = sorted(glob.glob(os.path.join(good_seq_dir, "f*.png")))
    if not bad_frames or not good_frames:
        raise RuntimeError("Missing frame files in bad/good sequence directory.")

    bad_by_name = {os.path.basename(p): p for p in bad_frames}
    good_by_name = {os.path.basename(p): p for p in good_frames}
    shared = sorted(set(bad_by_name.keys()) & set(good_by_name.keys()))
    if not shared:
        raise RuntimeError("No shared frame names between bad and good sequence.")

    center_name = shared[len(shared) // 2]
    return center_name, bad_by_name[center_name], good_by_name[center_name]


def _collect_sequence_paths(windows_root: str, split: str) -> List[SequencePaths]:
    """Collect sequence metadata for all samples that have bad/good frames and GT maps."""
    gt_glob = os.path.join(windows_root, split, "degrade_gt", "*", "seq_*", "center.npz")
    gt_paths = sorted(glob.glob(gt_glob))
    out: List[SequencePaths] = []

    for gt_path in gt_paths:
        seq_dir = os.path.dirname(gt_path)
        seq_name = os.path.basename(seq_dir)
        video_id = os.path.basename(os.path.dirname(seq_dir))

        bad_seq_dir = os.path.join(windows_root, split, "bad", video_id, seq_name)
        good_seq_dir = os.path.join(windows_root, split, "good", video_id, seq_name)
        if not os.path.isdir(bad_seq_dir) or not os.path.isdir(good_seq_dir):
            continue

        try:
            frame_name, bad_frame_path, good_frame_path = _find_center_shared_frame(
                bad_seq_dir, good_seq_dir
            )
        except Exception:
            continue

        out.append(
            SequencePaths(
                video_id=video_id,
                seq_name=seq_name,
                frame_name=frame_name,
                bad_frame_path=bad_frame_path,
                good_frame_path=good_frame_path,
                gt_path=gt_path,
            )
        )

    return out


def _load_gain_and_mask(gt_path: str, gain_mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load gain/mask from npz and normalize shape/dtype for downstream rendering."""
    with np.load(gt_path) as d:
        if "gain" not in d:
            raise RuntimeError(f"Missing 'gain' in: {gt_path}")
        gain = d["gain"].astype(np.float32)
        mask = d["mask"].astype(np.float32) if "mask" in d else np.ones_like(gain, dtype=np.float32)

    if gain.ndim != 2:
        gain = np.squeeze(gain)
    if mask.ndim != 2:
        mask = np.squeeze(mask)
    if gain.ndim != 2 or mask.ndim != 2:
        raise RuntimeError(f"Expected 2D gain/mask in: {gt_path}")

    if gain_mode == "correction":
        gain = 1.0 / np.clip(gain, 1e-4, None)

    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
    return gain.astype(np.float32), mask


def _resize_to_hw(arr: np.ndarray, h: int, w: int, is_mask: bool = False) -> np.ndarray:
    """Resize arrays to image size while preserving mask boundaries with nearest-neighbor."""
    if arr.shape == (h, w):
        return arr
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    resized = cv2.resize(arr, (w, h), interpolation=interp)
    return resized.astype(arr.dtype, copy=False)


def _compute_diff_score(bad_u8: np.ndarray, good_u8: np.ndarray, mask: np.ndarray) -> float:
    """Compute mean absolute bad-vs-good difference, masked when a valid mask is present."""
    bad = bad_u8.astype(np.float32) / 255.0
    good = good_u8.astype(np.float32) / 255.0
    diff = np.abs(bad - good)
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    den = float(np.sum(m))
    if den > 1e-6:
        return float(np.sum(diff * m) / den)
    return float(np.mean(diff))


def _gain_to_gray_bgr(gain_map: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map gain values into a neutral grayscale image for side-by-side display."""
    g = np.clip(gain_map.astype(np.float32), vmin, vmax)
    if vmin < 1.0 < vmax:
        up_span = max(vmax - 1.0, 1e-6)
        down_span = max(1.0 - vmin, 1e-6)
        norm = np.where(
            g >= 1.0,
            0.5 + 0.5 * ((g - 1.0) / up_span),
            0.5 - 0.5 * ((1.0 - g) / down_span),
        )
    else:
        span = max(vmax - vmin, 1e-6)
        norm = (g - vmin) / span
    u8 = (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def _render_triplet_row(
    sample: PreparedSample,
    vmin: float,
    vmax: float,
) -> np.ndarray:
    """Render [bad, gain, good] as a single horizontal row."""
    bad_vis = cv2.cvtColor(sample.bad_u8, cv2.COLOR_GRAY2BGR)
    good_vis = cv2.cvtColor(sample.good_u8, cv2.COLOR_GRAY2BGR)
    gain_vis = _gain_to_gray_bgr(sample.gain, vmin=vmin, vmax=vmax)
    return np.hstack([bad_vis, gain_vis, good_vis])


def _choose_samples(
    samples: List[PreparedSample],
    selection: str,
    num: int,
    seed: int,
) -> List[PreparedSample]:
    """Order and limit examples according to the requested selection policy."""
    if selection == "largest_diff":
        ordered = sorted(samples, key=lambda s: s.score, reverse=True)
    elif selection == "random":
        ordered = list(samples)
        rnd = random.Random(seed)
        rnd.shuffle(ordered)
    else:
        ordered = sorted(samples, key=lambda s: (s.paths.video_id, s.paths.seq_name))

    if num <= 0:
        return ordered
    return ordered[: min(num, len(ordered))]


def _build_contact_sheet(rows: List[np.ndarray], cols: int) -> np.ndarray:
    """Pack per-example rows into a simple fixed-column contact sheet."""
    if not rows:
        raise RuntimeError("Cannot build contact sheet from empty row list.")
    cols = max(1, int(cols))
    h, w = rows[0].shape[:2]
    n = len(rows)
    grid_rows = int(math.ceil(float(n) / float(cols)))
    sheet = np.zeros((grid_rows * h, cols * w, 3), dtype=np.uint8)
    for i, row in enumerate(rows):
        rr = i // cols
        cc = i % cols
        sheet[rr * h : (rr + 1) * h, cc * w : (cc + 1) * w] = row
    return sheet


def _resolve_gain_display_range(
    selected: List[PreparedSample],
    gain_vmin: float | None,
    gain_vmax: float | None,
) -> Tuple[float, float]:
    """Choose robust display bounds so gain images are readable across examples."""
    if not selected:
        raise RuntimeError("No selected samples to resolve gain range.")

    all_gain = np.concatenate([s.gain.reshape(-1) for s in selected]).astype(np.float32)
    p1 = float(np.percentile(all_gain, 1.0))
    p99 = float(np.percentile(all_gain, 99.0))

    if gain_vmin is None:
        gain_vmin = min(p1, 1.0)
    if gain_vmax is None:
        gain_vmax = max(p99, 1.0)

    if gain_vmax <= gain_vmin:
        center = float(np.mean(all_gain))
        gain_vmin = center - 0.1
        gain_vmax = center + 0.1

    if (gain_vmax - gain_vmin) < 1e-4:
        gain_vmax = gain_vmin + 1e-4

    return float(gain_vmin), float(gain_vmax)


def _prepare_sample(paths: SequencePaths, gain_mode: str) -> PreparedSample:
    """Load and align one example triplet, then compute its ranking score."""
    bad = _read_gray_u8(paths.bad_frame_path)
    good = _read_gray_u8(paths.good_frame_path)
    if bad.shape != good.shape:
        good = _resize_to_hw(good, bad.shape[0], bad.shape[1], is_mask=False)

    gain, mask = _load_gain_and_mask(paths.gt_path, gain_mode=gain_mode)
    gain = _resize_to_hw(gain, bad.shape[0], bad.shape[1], is_mask=False)
    mask = np.clip(_resize_to_hw(mask, bad.shape[0], bad.shape[1], is_mask=True), 0.0, 1.0)

    return PreparedSample(
        paths=paths,
        bad_u8=bad,
        good_u8=good,
        gain=gain,
        score=_compute_diff_score(bad, good, mask),
    )


def _write_image_or_raise(path: str, image: np.ndarray) -> None:
    """Write image to disk and raise an explicit error when OpenCV fails."""
    if not cv2.imwrite(path, image):
        raise RuntimeError(f"Failed to write image: {path}")


def _build_manifest_entry(rank: int, sample: PreparedSample, output_png: str) -> dict:
    """Create one manifest row with traceable inputs and ranking metadata."""
    return {
        "rank": rank,
        "video_id": sample.paths.video_id,
        "seq_name": sample.paths.seq_name,
        "frame_name": sample.paths.frame_name,
        "score_mean_abs_bad_good_masked": float(sample.score),
        "gt_path": sample.paths.gt_path,
        "bad_frame_path": sample.paths.bad_frame_path,
        "good_frame_path": sample.paths.good_frame_path,
        "output_png": output_png,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="data/echonet_clips_14_03")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    ap.add_argument("--out_dir", type=str, default="previews/echonet_14_03_triplets")
    ap.add_argument(
        "--selection",
        type=str,
        default="largest_diff",
        choices=["largest_diff", "random", "first"],
        help="How to choose examples before taking --num.",
    )
    ap.add_argument("--num", type=int, default=12, help="Number of examples to export. <=0 means all.")
    ap.add_argument("--seed", type=int, default=1337, help="Used only for random selection.")
    ap.add_argument(
        "--gain_mode",
        type=str,
        default="degradation",
        choices=["degradation", "correction"],
        help="degradation=good->bad (stored GT), correction=bad->good (inverse map).",
    )
    ap.add_argument("--gain_vmin", type=float, default=None, help="Optional fixed lower display bound.")
    ap.add_argument("--gain_vmax", type=float, default=None, help="Optional fixed upper display bound.")
    ap.add_argument("--sheet_cols", type=int, default=2, help="Columns for overview contact sheet.")
    args = ap.parse_args()

    windows_root = _resolve_windows_root(args.data_root)
    seq_paths = _collect_sequence_paths(windows_root, args.split)
    if not seq_paths:
        raise RuntimeError(
            f"No paired sequences found under '{windows_root}/{args.split}'. "
            "Check that bad/good/degrade_gt folders exist."
        )

    prepared: List[PreparedSample] = []
    skipped = 0
    for p in seq_paths:
        try:
            prepared.append(_prepare_sample(p, gain_mode=args.gain_mode))
        except Exception as exc:
            skipped += 1
            print(f"[WARN] skip {p.video_id}/{p.seq_name}: {exc}")

    if not prepared:
        raise RuntimeError("No valid examples could be prepared.")

    selected = _choose_samples(prepared, selection=args.selection, num=args.num, seed=args.seed)
    if not selected:
        raise RuntimeError("No samples selected.")

    gain_vmin, gain_vmax = _resolve_gain_display_range(
        selected, gain_vmin=args.gain_vmin, gain_vmax=args.gain_vmax
    )

    os.makedirs(args.out_dir, exist_ok=True)
    examples_dir = os.path.join(args.out_dir, "examples")
    os.makedirs(examples_dir, exist_ok=True)

    rows: List[np.ndarray] = []
    manifest = []
    for i, sample in enumerate(selected):
        row = _render_triplet_row(
            sample,
            vmin=gain_vmin,
            vmax=gain_vmax,
        )
        rows.append(row)

        out_name = f"{i:03d}_{sample.paths.video_id}_{sample.paths.seq_name}.png"
        out_path = os.path.join(examples_dir, out_name)
        _write_image_or_raise(out_path, row)

        manifest.append(_build_manifest_entry(i, sample, out_path))
        print(f"[{i + 1:03d}/{len(selected):03d}] wrote {out_path}")

    sheet = _build_contact_sheet(rows, cols=args.sheet_cols)
    overview_path = os.path.join(args.out_dir, f"overview_{args.split}_{args.gain_mode}.png")
    _write_image_or_raise(overview_path, sheet)

    manifest_path = os.path.join(args.out_dir, "selection_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "data_root": args.data_root,
                "windows_root": windows_root,
                "split": args.split,
                "gain_mode": args.gain_mode,
                "selection": args.selection,
                "num_requested": int(args.num),
                "num_exported": int(len(selected)),
                "prepared_total": int(len(prepared)),
                "skipped_total": int(skipped),
                "gain_display_range": [float(gain_vmin), float(gain_vmax)],
                "examples": manifest,
            },
            f,
            indent=2,
        )

    print("\nDone.")
    print(f"Exported examples: {len(selected)}")
    print(f"Prepared total: {len(prepared)}  Skipped: {skipped}")
    print(f"Overview: {overview_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
