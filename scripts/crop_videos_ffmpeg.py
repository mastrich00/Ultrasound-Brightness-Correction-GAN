#!/usr/bin/env python3
"""
Crop videos under a data folder using ffmpeg while preserving folder structure.

Example:
    python scripts/crop_videos_ffmpeg.py `
    --input_root data/Kollmann_05_02_26 `
    --out_root data/Kollmann_05_02_26_cropped `
    --crop_w 766 --crop_h 564 --align bottom-center `
    --resize_w 768 --resize_h 576 `
    --log data/Kollmann_05_02_26_cropped/crop_log.json
"""

import argparse
import glob
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

ALIGN_CHOICES = [
    "center",
    "top-left",
    "top-center",
    "top-right",
    "left-center",
    "right-center",
    "bottom-left",
    "bottom-center",
    "bottom-right",
]

DEFAULT_EXTENSIONS = ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.mpg", "*.mpeg", "*.m4v"]


def ensure_dir(path: str) -> None:
    """Create a directory path if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def have_ffmpeg() -> bool:
    """Return True only when both ffmpeg and ffprobe are available on PATH."""
    try:
        for binary in ("ffmpeg", "ffprobe"):
            subprocess.run(
                [binary, "-version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        return True
    except Exception:
        return False


def list_videos(input_root: str, extensions: List[str], out_root: str) -> List[str]:
    """Collect unique matching videos under input_root and ignore files under out_root."""
    input_root_abs = os.path.abspath(input_root)
    out_root_abs = os.path.abspath(out_root)

    videos: List[str] = []
    for pattern in extensions:
        matches = glob.glob(os.path.join(input_root_abs, "**", pattern), recursive=True)
        videos.extend(matches)

    unique_sorted: List[str] = []
    seen = set()
    for p in sorted(videos):
        ap = os.path.abspath(p)
        if ap in seen:
            continue
        seen.add(ap)
        # Avoid re-processing outputs when out_root is inside input_root.
        if ap.startswith(out_root_abs + os.sep) or ap == out_root_abs:
            continue
        unique_sorted.append(ap)

    return unique_sorted


def probe_video_size(video_path: str) -> Tuple[int, int]:
    """Read width and height from the first video stream via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        video_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stdout.strip())
    payload = json.loads(res.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise RuntimeError("No video stream found.")
    width = int(streams[0].get("width", 0))
    height = int(streams[0].get("height", 0))
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid size from ffprobe: {width}x{height}")
    return width, height


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_root", type=str, default="data", help="Root folder containing source videos.")
    ap.add_argument("--out_root", type=str, required=True, help="Output root for cropped videos.")
    ap.add_argument("--crop_w", type=int, required=True, help="Crop width in pixels.")
    ap.add_argument("--crop_h", type=int, required=True, help="Crop height in pixels.")
    ap.add_argument(
        "--align",
        type=str,
        default="center",
        choices=ALIGN_CHOICES,
        help="Anchor position when x/y are not provided.",
    )
    ap.add_argument("--x", type=int, default=None, help="Left crop origin. Overrides align x.")
    ap.add_argument("--y", type=int, default=None, help="Top crop origin. Overrides align y.")
    ap.add_argument("--extensions", nargs="*", default=DEFAULT_EXTENSIONS)
    ap.add_argument(
        "--output_ext",
        type=str,
        default=".mp4",
        help="Output extension, e.g. .mp4 or .mov.",
    )
    ap.add_argument("--preset", type=str, default="medium", help="x264 preset.")
    ap.add_argument("--crf", type=int, default=18, help="x264 CRF (lower=better quality).")
    ap.add_argument("--resize_w", type=int, default=None, help="Optional output width after crop.")
    ap.add_argument("--resize_h", type=int, default=None, help="Optional output height after crop.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    ap.add_argument("--skip_existing", action="store_true", help="Skip outputs that already exist.")
    ap.add_argument(
        "--allow_smaller_crop",
        action="store_true",
        help="If crop size is larger than source, clamp crop to source size.",
    )
    ap.add_argument("--dry_run", action="store_true", help="Print planned operations without running ffmpeg.")
    ap.add_argument("--log", type=str, default=None, help="Optional JSON log path.")
    return ap.parse_args()


def fail_with_message(message: str) -> None:
    """Print an error to stderr and exit with status code 1."""
    print(message, file=sys.stderr)
    sys.exit(1)


def validate_args(args: argparse.Namespace) -> None:
    """Validate argument combinations that are required by downstream logic."""
    if args.crop_w <= 0 or args.crop_h <= 0:
        fail_with_message("--crop_w and --crop_h must be positive.")
    if (args.resize_w is None) != (args.resize_h is None):
        fail_with_message("Provide both --resize_w and --resize_h together.")
    if args.resize_w is not None and (args.resize_w <= 0 or args.resize_h <= 0):
        fail_with_message("--resize_w and --resize_h must be positive.")
    if args.skip_existing and args.overwrite:
        fail_with_message("Use either --skip_existing or --overwrite, not both.")


def normalize_output_ext(output_ext: str) -> str:
    """Ensure output extensions always start with a leading dot."""
    return output_ext if output_ext.startswith(".") else f".{output_ext}"


def maybe_add_resize(entry: Dict[str, str], resize_w: Optional[int], resize_h: Optional[int]) -> None:
    """Attach resize metadata to a log entry when resize is enabled."""
    if resize_w is not None and resize_h is not None:
        entry["resize"] = f"{resize_w}x{resize_h}"


def existing_output_reason(dst_path: str, skip_existing: bool, overwrite: bool) -> Optional[str]:
    """Return the skip reason when an output file exists, otherwise None."""
    if not os.path.exists(dst_path):
        return None
    if skip_existing:
        return "exists"
    if not overwrite:
        return "exists (use --overwrite)"
    return None


def format_crop(crop_w: int, crop_h: int, x: int, y: int) -> str:
    """Format crop geometry consistently for logs."""
    return f"{crop_w}x{crop_h}+{x}+{y}"


def compute_crop_origin(
    input_w: int,
    input_h: int,
    crop_w: int,
    crop_h: int,
    align: str,
    x_override: Optional[int],
    y_override: Optional[int],
) -> Tuple[int, int]:
    """Resolve crop origin from alignment and explicit x/y overrides."""
    if x_override is not None:
        x = int(x_override)
    else:
        if "left" in align:
            x = 0
        elif "right" in align:
            x = input_w - crop_w
        else:
            x = (input_w - crop_w) // 2

    if y_override is not None:
        y = int(y_override)
    else:
        if "top" in align:
            y = 0
        elif "bottom" in align:
            y = input_h - crop_h
        else:
            y = (input_h - crop_h) // 2

    if x < 0 or y < 0 or (x + crop_w) > input_w or (y + crop_h) > input_h:
        raise ValueError(
            f"Invalid crop origin x={x}, y={y} for source={input_w}x{input_h}, crop={crop_w}x{crop_h}"
        )
    return x, y


def crop_video_ffmpeg(
    src_path: str,
    dst_path: str,
    crop_w: int,
    crop_h: int,
    x: int,
    y: int,
    resize_w: Optional[int],
    resize_h: Optional[int],
    preset: str,
    crf: int,
    overwrite: bool,
) -> Tuple[int, str]:
    """Run ffmpeg crop/resize and return (exit_code, combined_output)."""
    ensure_dir(os.path.dirname(dst_path))
    filters = [f"crop={crop_w}:{crop_h}:{x}:{y}"]
    if resize_w is not None and resize_h is not None:
        filters.append(f"scale={resize_w}:{resize_h}:flags=lanczos")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y" if overwrite else "-n",
        "-i",
        src_path,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        ",".join(filters),
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        dst_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return res.returncode, res.stdout


def main() -> None:
    args = parse_args()
    validate_args(args)

    if not have_ffmpeg():
        fail_with_message("ffmpeg and ffprobe not found on PATH. Install ffmpeg.")

    input_root_abs = os.path.abspath(args.input_root)
    out_root_abs = os.path.abspath(args.out_root)
    out_ext = normalize_output_ext(args.output_ext)

    videos = list_videos(input_root_abs, args.extensions, out_root_abs)
    if not videos:
        fail_with_message("No videos found under input_root with provided extensions.")

    ensure_dir(out_root_abs)
    logs: List[Dict[str, str]] = []
    ok_count = 0
    skip_count = 0
    fail_count = 0

    # Process each discovered video and mirror its relative path under out_root.
    for src_path in tqdm(videos, desc="cropping videos"):
        rel = os.path.relpath(src_path, input_root_abs)
        rel_no_ext, _ = os.path.splitext(rel)
        dst_path = os.path.join(out_root_abs, rel_no_ext + out_ext)
        ensure_dir(os.path.dirname(dst_path))

        reason = existing_output_reason(dst_path, args.skip_existing, args.overwrite)
        if reason is not None:
            skip_count += 1
            logs.append({"status": "skipped", "src": src_path, "dst": dst_path, "reason": reason})
            continue

        try:
            # Probe source dimensions before computing anchored crop coordinates.
            in_w, in_h = probe_video_size(src_path)
            crop_w = args.crop_w
            crop_h = args.crop_h

            if crop_w > in_w or crop_h > in_h:
                if args.allow_smaller_crop:
                    crop_w = min(crop_w, in_w)
                    crop_h = min(crop_h, in_h)
                else:
                    raise ValueError(
                        f"Requested crop {crop_w}x{crop_h} exceeds source size {in_w}x{in_h}. "
                        "Use --allow_smaller_crop to clamp."
                    )

            x, y = compute_crop_origin(
                input_w=in_w,
                input_h=in_h,
                crop_w=crop_w,
                crop_h=crop_h,
                align=args.align,
                x_override=args.x,
                y_override=args.y,
            )
            crop_label = format_crop(crop_w, crop_h, x, y)

            # In dry-run mode, log what would happen and move to the next file.
            if args.dry_run:
                skip_count += 1
                entry: Dict[str, str] = {
                    "status": "planned",
                    "src": src_path,
                    "dst": dst_path,
                    "crop": crop_label,
                }
                maybe_add_resize(entry, args.resize_w, args.resize_h)
                logs.append(entry)
                continue

            # Execute ffmpeg and capture output for structured failure logging.
            rc, ffmpeg_log = crop_video_ffmpeg(
                src_path=src_path,
                dst_path=dst_path,
                crop_w=crop_w,
                crop_h=crop_h,
                x=x,
                y=y,
                resize_w=args.resize_w,
                resize_h=args.resize_h,
                preset=args.preset,
                crf=args.crf,
                overwrite=args.overwrite,
            )
            if rc != 0:
                fail_count += 1
                logs.append(
                    {
                        "status": "failed",
                        "src": src_path,
                        "dst": dst_path,
                        "error": ffmpeg_log.strip(),
                    }
                )
                continue

            ok_count += 1
            entry = {
                "status": "ok",
                "src": src_path,
                "dst": dst_path,
                "crop": crop_label,
            }
            maybe_add_resize(entry, args.resize_w, args.resize_h)
            logs.append(entry)
        except Exception as exc:
            fail_count += 1
            logs.append({"status": "failed", "src": src_path, "dst": dst_path, "error": str(exc)})

    if args.log:
        ensure_dir(os.path.dirname(os.path.abspath(args.log)))
        with open(args.log, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=2)

    print("\n=== Crop summary ===")
    print(f"Input videos: {len(videos)}")
    print(f"Cropped:      {ok_count}")
    print(f"Skipped:      {skip_count}")
    print(f"Failed:       {fail_count}")
    print("Done.")


if __name__ == "__main__":
    main()
