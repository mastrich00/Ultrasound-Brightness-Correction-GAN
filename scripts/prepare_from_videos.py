"""
Robust video → frames → time-spaced windows.

Features:
- Backends: ffmpeg (preferred), imageio, pyav, opencv.
- Limits: max frames per video, max windows per video.
- Time gap inside a window: e.g., 0.25 s between frames to avoid near-duplicates.
- Window start step in seconds or in frames.

Writes:
  frames/{train,val}/vidXXX/f00000.png ...
  windows/{train,val}/vidXXX/seq_[start]/f00.png..f{win-1}.png
  frames/.../_meta.json with {"effective_fps": ...}
"""

import os, argparse, glob, sys, shutil, subprocess, json
from tqdm import tqdm
import numpy as np
import json

# Silence verbose logs if libraries honor these
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


# ------------------------- decoders -------------------------


def _extract_with_opencv(video_path, fps_target, out_dir, max_frames=None):
    import cv2

    # Attempt to lower ffmpeg verbosity through OpenCV option string (not guaranteed)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0.0
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(src_fps / fps_target)) if fps_target else 1, 1)
    idx = 0
    kept = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            if frame is None:
                idx += 1
                continue
            if frame.ndim == 3:
                gray = (
                    0.114 * frame[:, :, 0]
                    + 0.587 * frame[:, :, 1]
                    + 0.299 * frame[:, :, 2]
                ).astype(np.uint8)
            else:
                gray = frame.astype(np.uint8)
            name = f"f{kept:05d}.png"
            cv2.imwrite(os.path.join(out_dir, name), gray)
            kept += 1
            if max_frames and kept >= max_frames:
                break
        idx += 1
    cap.release()
    return kept, src_fps


def _extract_with_imageio(video_path, fps_target, out_dir, max_frames=None):
    import imageio.v3 as iio

    try:
        meta = iio.immeta(video_path)
        src_fps = float(meta.get("fps", 25.0)) if meta else 25.0
    except Exception:
        src_fps = 25.0
    step = max(int(round(src_fps / fps_target)) if fps_target else 1, 1)
    kept = 0
    for idx, frame in enumerate(iio.imiter(video_path)):
        if idx % step != 0:
            continue
        if frame is None:
            continue
        if frame.ndim == 3:
            gray = (
                0.114 * frame[:, :, 2] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 0]
            ).astype(np.uint8)
        else:
            gray = frame.astype(np.uint8)
        name = f"f{kept:05d}.png"
        iio.imwrite(os.path.join(out_dir, name), gray)
        kept += 1
        if max_frames and kept >= max_frames:
            break
    return kept, src_fps


def _extract_with_pyav(video_path, fps_target, out_dir, max_frames=None):
    import av

    av.logging.set_level(av.logging.ERROR)
    container = av.open(video_path)
    stream = container.streams.video[0]
    try:
        rate = (
            float(stream.average_rate)
            if stream.average_rate
            else float(stream.base_rate)
        )
    except Exception:
        rate = 25.0
    src_fps = rate if rate and rate > 0 else 25.0
    step = max(int(round(src_fps / fps_target)) if fps_target else 1, 1)
    kept = 0
    idx = 0
    from imageio.v3 import imwrite

    for frame in container.decode(stream):
        if idx % step == 0:
            img = frame.to_ndarray(format="gray")
            name = f"f{kept:05d}.png"
            imwrite(os.path.join(out_dir, name), img)
            kept += 1
            if max_frames and kept >= max_frames:
                break
        idx += 1
    container.close()
    return kept, src_fps


def _extract_with_ffmpeg(video_path, fps_target, out_dir, max_frames=None):
    """Use system ffmpeg to decode anything reliably and write gray PNGs.
    Requires ffmpeg in PATH. Suppresses mjpeg APP warnings.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH")
    vf_chain = []
    if fps_target and fps_target > 0:
        vf_chain.append(f"fps={fps_target}")
    vf_chain.append("format=gray")
    vf = ",".join(vf_chain)
    # Windows-safe quoting
    out_pattern = os.path.join(out_dir, "f%05d.png")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-nostdin",
        "-err_detect",
        "ignore_err",
        "-i",
        video_path,
        "-vf",
        vf,
        "-vsync",
        "vfr",
        out_pattern,
    ]
    if max_frames and max_frames > 0:
        cmd += ["-vframes", str(max_frames)]
    cmd.append(os.path.join(out_dir, "f%05d.png"))
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()}")
    # Count written files
    kept = len([f for f in os.listdir(out_dir) if f.lower().endswith(".png")])
    return kept, float(fps_target or 0.0)


def extract_frames(
    video_path, out_dir, fps=None, prefer_backend="auto", max_frames=None
):
    os.makedirs(out_dir, exist_ok=True)
    backends_auto = ("ffmpeg", "imageio", "pyav", "opencv")
    order = backends_auto if prefer_backend == "auto" else (prefer_backend,)
    last_err = "unknown"
    for backend in order:
        try:
            if backend == "ffmpeg":
                kept, src = _extract_with_ffmpeg(
                    video_path, fps, out_dir, max_frames=max_frames
                )
            elif backend == "imageio":
                kept, src = _extract_with_imageio(
                    video_path, fps, out_dir, max_frames=max_frames
                )
            elif backend == "pyav":
                kept, src = _extract_with_pyav(
                    video_path, fps, out_dir, max_frames=max_frames
                )
            elif backend == "opencv":
                kept, src = _extract_with_opencv(
                    video_path, fps, out_dir, max_frames=max_frames
                )
            else:
                continue
            if kept > 0:
                return kept, backend, src
        except Exception as e:
            last_err = str(e)
            # cleanup any partials when switching backend
            # do not remove directory if contains files from earlier successes
            continue
    raise RuntimeError(f"All decoders failed for {video_path}. Last error: {last_err}")


def make_windows(
    src_dir,
    dst_dir,
    win,
    max_windows=None,
    stride=1,
    frame_gap_seconds=0.25,
    window_start_step_seconds=None,
):
    import imageio.v3 as iio, glob as _g, json, math, os

    frames = sorted(_g.glob(os.path.join(src_dir, "*.png")))
    if len(frames) == 0:
        return

    # read effective fps; default 25 if missing
    eff_fps = 25.0
    meta_path = os.path.join(src_dir, "_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                eff_fps = float(json.load(f).get("effective_fps", 25.0))
        except Exception:
            pass

    # convert time gaps to frame steps
    gap_frames = max(1, int(round(frame_gap_seconds * eff_fps)))
    start_step = (
        max(1, int(round(window_start_step_seconds * eff_fps)))
        if window_start_step_seconds
        else int(stride)
    )

    # candidate window starts so that last index exists: si + (win-1)*gap_frames
    last_valid_start = len(frames) - (win - 1) * gap_frames
    if last_valid_start <= 0:
        return
    starts = list(range(0, last_valid_start, start_step))

    # optional cap on number of windows
    if max_windows and max_windows > 0 and len(starts) > max_windows:
        step = len(starts) / float(max_windows)
        picks = [starts[int(round(i * step))] for i in range(max_windows)]
        starts = sorted(set(min(s, last_valid_start - 1) for s in picks))[:max_windows]

    # write spaced windows
    for si in starts:
        seq_dir = os.path.join(dst_dir, f"seq_{si:05d}")
        os.makedirs(seq_dir, exist_ok=True)
        for j in range(win):
            idx = si + j * gap_frames
            if idx >= len(frames):
                break
            img = iio.imread(frames[idx])
            iio.imwrite(os.path.join(seq_dir, f"f{j:02d}.png"), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--win", type=int, default=5)
    ap.add_argument("--split_ratio", type=float, default=0.8)
    ap.add_argument(
        "--extensions",
        nargs="*",
        default=["*.mp4", "*.avi", "*.mov", "*.mkv", "*.mpg", "*.mpeg", "*.m4v"],
    )
    ap.add_argument(
        "--prefer_backend",
        choices=["auto", "ffmpeg", "imageio", "pyav", "opencv"],
        default="auto",
        help="Use ffmpeg first to avoid MJPEG parser spam. Install ffmpeg and set PATH.",
    )
    ap.add_argument(
        "--max_frames_per_video",
        type=int,
        default=0,
        help="0 means all frames. If >0, cap frames extracted per video.",
    )
    ap.add_argument(
        "--max_windows_per_video",
        type=int,
        default=0,
        help="0 means all windows. If >0, cap windows created per video.",
    )
    ap.add_argument(
        "--window_stride",
        type=int,
        default=1,
        help="Stride between window starts before limiting (default 1).",
    )
    ap.add_argument(
        "--frame_gap_seconds",
        type=float,
        default=0.25,
        help="Min time gap between frames INSIDE each window.",
    )
    ap.add_argument(
        "--window_start_step_seconds",
        type=float,
        default=None,
        help="Step between window starts in seconds. If None, uses --window_stride frames.",
    )
    args = ap.parse_args()

    frames_train = os.path.join(args.out_dir, "frames/train")
    frames_val = os.path.join(args.out_dir, "frames/val")
    win_train = os.path.join(args.out_dir, "windows/train")
    win_val = os.path.join(args.out_dir, "windows/val")
    for d in [frames_train, frames_val, win_train, win_val]:
        os.makedirs(d, exist_ok=True)

    videos = []
    for pat in args.extensions:
        videos.extend(glob.glob(os.path.join(args.video_dir, pat)))
    videos = sorted(videos)
    if len(videos) == 0:
        print("No videos found with given extensions.", file=sys.stderr)
        sys.exit(1)

    n_train = int(len(videos) * args.split_ratio)
    vids_train = videos[:n_train]
    vids_val = videos[n_train:]

    print("Extracting frames...")
    for i, v in enumerate(tqdm(vids_train, desc="train videos")):
        out = os.path.join(frames_train, f"vid{i:03d}")
        os.makedirs(out, exist_ok=True)
        kept, backend, fps_src = extract_frames(
            v,
            out,
            fps=args.fps,
            prefer_backend=args.prefer_backend,
            max_frames=args.max_frames_per_video,
        )
        eff_fps = (
            float(args.fps)
            if args.fps
            else (float(fps_src) if fps_src and fps_src > 0 else 25.0)
        )
        with open(os.path.join(out, "_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"effective_fps": eff_fps}, f)

        make_windows(
            out,
            os.path.join(win_train, f"vid{i:03d}"),
            args.win,
            max_windows=args.max_windows_per_video,
            stride=args.window_stride,
            frame_gap_seconds=args.frame_gap_seconds,
            window_start_step_seconds=args.window_start_step_seconds,
        )

    for i, v in enumerate(tqdm(vids_val, desc="val videos")):
        out = os.path.join(frames_val, f"vid{i:03d}")
        os.makedirs(out, exist_ok=True)
        kept, backend, fps_src = extract_frames(
            v,
            out,
            fps=args.fps,
            prefer_backend=args.prefer_backend,
            max_frames=args.max_frames_per_video,
        )
        eff_fps = (
            float(args.fps)
            if args.fps
            else (float(fps_src) if fps_src and fps_src > 0 else 25.0)
        )
        with open(os.path.join(out, "_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"effective_fps": eff_fps}, f)
        make_windows(
            out,
            os.path.join(win_train, f"vid{i:03d}"),
            args.win,
            max_windows=args.max_windows_per_video,
            stride=args.window_stride,
            frame_gap_seconds=args.frame_gap_seconds,
            window_start_step_seconds=args.window_start_step_seconds,
        )

    print("Done.")


if __name__ == "__main__":
    main()
