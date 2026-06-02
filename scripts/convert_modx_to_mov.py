#!/usr/bin/env python3
"""
Convert every video ending with ``_mod.mp4`` or ``_mod1..9.mp4`` to ``.mov`` at 960x720.

Example:
    python scripts/convert_modx_to_mov.py --root data/Kollmann_13_04
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def find_inputs(root: Path, pattern: re.Pattern[str]) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and pattern.search(p.name))


def convert_file(src: Path, dst: Path, width: int, height: int, overwrite: bool) -> tuple[int, str]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y" if overwrite else "-n",
        "-i",
        str(src),
        "-vf",
        f"scale={width}:{height}",
        "-c:v",
        "prores_ks",
        "-profile:v",
        "3",
        "-pix_fmt",
        "yuv422p10le",
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, proc.stdout


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Recursively convert *_mod.mp4 and *_mod[1-9].mp4 to .mov at 960x720.")
    ap.add_argument("--root", type=Path, default=Path("data") / "Kollmann_13_04", help="Folder to search recursively.")
    ap.add_argument(
        "--name_regex",
        type=str,
        default=r"_mod([1-9])?\.mp4$",
        help="Regex applied to filename only (case-insensitive).",
    )
    ap.add_argument("--width", type=int, default=960, help="Output width.")
    ap.add_argument("--height", type=int, default=720, help="Output height.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing .mov outputs.")
    ap.add_argument("--dry_run", action="store_true", help="Only print planned conversions.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    root = args.root.resolve()
    if not root.exists() or not root.is_dir():
        print(f"Root folder not found: {root}", file=sys.stderr)
        return 2

    if not have_ffmpeg():
        print("ffmpeg not found on PATH. Please install ffmpeg.", file=sys.stderr)
        return 2

    name_pattern = re.compile(args.name_regex, flags=re.IGNORECASE)
    inputs = find_inputs(root, name_pattern)
    if not inputs:
        print(f"No files matched regex {args.name_regex!r} under {root}")
        return 0

    print(f"Found {len(inputs)} matching file(s) under {root}")

    ok = 0
    skipped = 0
    failed = 0

    for src in inputs:
        dst = src.with_suffix(".mov")

        if dst.exists() and not args.overwrite:
            print(f"[SKIP] {src} -> {dst} (already exists; use --overwrite)")
            skipped += 1
            continue

        print(f"[CONVERT] {src} -> {dst}")
        if args.dry_run:
            continue

        rc, log = convert_file(src, dst, args.width, args.height, args.overwrite)
        if rc == 0:
            ok += 1
        else:
            failed += 1
            print(f"[FAIL] {src}")
            if log.strip():
                print(log.strip())

    if args.dry_run:
        print("Dry run only. No files were converted.")
        return 0

    print(f"Done. converted={ok}, skipped={skipped}, failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
