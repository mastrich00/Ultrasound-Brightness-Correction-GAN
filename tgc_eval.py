#!/usr/bin/env python3
"""
CLI for depth/texture ultrasound quality metrics.

Examples:
  python tgc_eval.py --frames-dir data/clip_frames --output-csv out.csv --output-json out.json
  python tgc_eval.py --video data/clip.mp4 --ref-video data/ref.mp4 --compute-fid --compute-kid --output-csv out.csv
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, List

import cv2
import numpy as np

from tgc_metrics import (
    FrameOptions,
    _evaluate_clip_with_options,
    evaluate_clip,
    save_clip_outputs,
)


def _iter_video_frames(video_path: Path, max_frames: int = 0, stride: int = 1) -> Iterator[np.ndarray]:
    """Yield grayscale frames from a video with optional stride and cap."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    idx = 0
    kept = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                yield gray
                kept += 1
                if max_frames > 0 and kept >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()


def _iter_frame_dir(frame_dir: Path, max_frames: int = 0, stride: int = 1) -> Iterator[np.ndarray]:
    """Yield grayscale images from a directory, sorted by filename."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted([p for p in frame_dir.iterdir() if p.suffix.lower() in exts and p.is_file()])
    kept = 0
    for idx, path in enumerate(paths):
        if idx % stride != 0:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        yield img
        kept += 1
        if max_frames > 0 and kept >= max_frames:
            break


def _load_source(video: str | None, frames_dir: str | None, max_frames: int, stride: int) -> List[np.ndarray]:
    """Load frames from exactly one source type."""
    if video is not None:
        return list(_iter_video_frames(Path(video), max_frames=max_frames, stride=stride))
    if frames_dir is not None:
        return list(_iter_frame_dir(Path(frames_dir), max_frames=max_frames, stride=stride))
    raise ValueError("Either video or frames_dir must be provided.")


def _load_reference_source(
    ref_video: str | None,
    ref_frames_dir: str | None,
    max_frames: int,
    stride: int,
) -> List[np.ndarray] | None:
    """Load optional reference frames; return None when unavailable/empty."""
    if not (ref_video or ref_frames_dir):
        return None
    ref_frames = _load_source(ref_video, ref_frames_dir, max_frames=max_frames, stride=stride)
    return ref_frames or None


def _build_frame_options(args: argparse.Namespace) -> FrameOptions:
    """Translate CLI flags into metric evaluation options."""
    return FrameOptions(
        dark_method=args.dark_method,
        dark_min_area=args.dark_min_area,
        n_median_rows=args.n_median_rows,
        n_bands=args.n_bands,
        levels=args.levels,
        band_height=args.band_height,
        hist_bins=args.hist_bins,
        depth_bins=args.depth_bins,
        compute_niqe=bool(args.compute_niqe),
        compute_brisque=bool(args.compute_brisque),
        cwssim_window_size=args.cwssim_window_size,
        cwssim_scales=args.cwssim_scales,
        cwssim_base_sigma=args.cwssim_base_sigma,
        cwssim_k=args.cwssim_k,
    )


def _evaluate_frames(
    frames: List[np.ndarray],
    ref_frames: List[np.ndarray] | None,
    options: FrameOptions,
):
    """
    Evaluate per-frame metrics.

    Keep the public `evaluate_clip` path for default options and use the
    options-aware path only when custom parameters are requested.
    """
    reference_iter = iter(ref_frames) if ref_frames is not None else None
    if options == FrameOptions():
        return evaluate_clip(iter(frames), reference_frames=reference_iter)
    return _evaluate_clip_with_options(iter(frames), reference_frames=reference_iter, options=options)


def _build_source_meta(
    args: argparse.Namespace,
    options: FrameOptions,
    stride: int,
    max_frames: int,
) -> dict:
    """Build metadata persisted to JSON so runs remain reproducible."""
    option_meta = asdict(options)
    option_meta.update(
        {
            "stride": stride,
            "max_frames": max_frames,
            "compute_fid": bool(args.compute_fid),
            "compute_kid": bool(args.compute_kid),
            "use_lpips": bool(args.use_lpips),
        }
    )
    return {
        "input_video": args.video,
        "input_frames_dir": args.frames_dir,
        "reference_video": args.ref_video,
        "reference_frames_dir": args.ref_frames_dir,
        "options": option_meta,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate ultrasound depth/texture metrics.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=str, default=None, help="Input clip video path.")
    src.add_argument("--frames-dir", type=str, default=None, help="Input frame directory.")

    ref = ap.add_mutually_exclusive_group(required=False)
    ref.add_argument("--ref-video", type=str, default=None, help="Reference video path.")
    ref.add_argument("--ref-frames-dir", type=str, default=None, help="Reference frame directory.")

    ap.add_argument("--output-csv", type=str, required=True, help="Path to save per-frame CSV.")
    ap.add_argument("--output-json", type=str, default=None, help="Optional JSON summary output.")

    ap.add_argument("--n-bands", type=int, default=8, help="Number of horizontal GLCM bands.")
    ap.add_argument("--levels", type=int, default=32, help="GLCM quantization levels.")
    ap.add_argument("--band-height", type=int, default=32, help="ENL band height in pixels.")
    ap.add_argument("--n-median-rows", type=int, default=1, help="Depth profile rolling median window.")
    ap.add_argument("--hist-bins", type=int, default=64, help="Histogram bins for Wasserstein/NMI metrics.")
    ap.add_argument("--depth-bins", type=int, default=8, help="Depth bins for depth-binned histogram Wasserstein.")
    ap.add_argument("--dark-method", choices=["otsu", "sauvola"], default="otsu", help="Dark region thresholding method.")
    ap.add_argument("--dark-min-area", type=int, default=50, help="Minimum dark component area.")
    ap.add_argument(
        "--cwssim-window-size",
        type=int,
        default=7,
        help="Local pooling window size for CW-SSIM approximation.",
    )
    ap.add_argument(
        "--cwssim-scales",
        type=int,
        default=3,
        help="Number of multi-scale responses for CW-SSIM approximation.",
    )
    ap.add_argument(
        "--cwssim-base-sigma",
        type=float,
        default=1.2,
        help="Base Gaussian sigma for CW-SSIM multi-scale responses.",
    )
    ap.add_argument(
        "--cwssim-k",
        type=float,
        default=1e-6,
        help="Stability constant for CW-SSIM approximation.",
    )
    ap.add_argument("--max-frames", type=int, default=0, help="Max frames (0 means all).")
    ap.add_argument("--stride", type=int, default=1, help="Frame stride.")
    ap.add_argument("--compute-fid", action="store_true", help="Compute FID-like distribution score if ref is given.")
    ap.add_argument("--compute-kid", action="store_true", help="Compute KID distribution score if ref is given.")
    ap.add_argument("--compute-niqe", action="store_true", help="Attempt NIQE when OpenCV quality module is available.")
    ap.add_argument("--compute-brisque", action="store_true", help="Attempt BRISQUE when OpenCV quality module is available.")
    ap.add_argument("--use-lpips", action="store_true", help="Compute LPIPS temporal metric when lpips is installed.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    stride = max(1, int(args.stride))
    max_frames = max(0, int(args.max_frames))

    # 1) Load input frames from video or frame directory.
    frames = _load_source(args.video, args.frames_dir, max_frames=max_frames, stride=stride)
    if not frames:
        raise RuntimeError("No frames loaded from input source.")

    # 2) Optionally load aligned reference frames for pairwise/distribution metrics.
    ref_frames = _load_reference_source(args.ref_video, args.ref_frames_dir, max_frames=max_frames, stride=stride)

    # 3) Build evaluation options and run per-frame metrics.
    options = _build_frame_options(args)
    df = _evaluate_frames(frames, ref_frames, options)

    # 4) Persist tabular results and optional aggregate JSON/artifact metrics.
    source_meta = _build_source_meta(args, options, stride=stride, max_frames=max_frames)

    save_clip_outputs(
        df,
        args.output_csv,
        args.output_json,
        source_meta=source_meta,
        generated_frames=frames,
        reference_frames=ref_frames,
        compute_fid=bool(args.compute_fid),
        compute_kid=bool(args.compute_kid),
        use_lpips=bool(args.use_lpips),
    )


if __name__ == "__main__":
    main()
