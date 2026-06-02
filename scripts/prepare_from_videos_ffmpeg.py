#!/usr/bin/env python3
"""
prepare_from_videos_ffmpeg.py

Scene-aware frame extraction using ffmpeg, with cropping and time-spaced windows.

Behavior (new):
- If --dataset_root is provided, expects:
    dataset_root/
      scene_001/
        good/   <-- videos here
        bad/    <-- videos here
      scene_002/
        ...
  Layout options:
    --layout paired (default):
      EchoNet-like paired IDs per bad video:
        out_dir/frames/{split}/{good,bad}/scene_###__<bad_video>/...
        out_dir/windows/{split}/{good,bad}/scene_###__<bad_video>/seq_.../f00.png
      If manual gain maps exist at:
        <gain_maps_root>/<scene>/<bad_video>.npz
      then writes:
        out_dir/windows/{split}/degrade_gt/scene_###__<bad_video>/seq_.../center.npz
    --layout legacy:
      keep prior behavior:
        out_dir/frames/{split}/{good,bad}/scene_###/<video>/...
        out_dir/windows/{split}/{good,bad}/scene_###/<video>/seq_.../f00.png
- Cropping: removes top <crop_top_frac> fraction and left/right <crop_lr_frac> each (applied to extracted PNGs).
- Train/val split is done per-scene using --split_ratio (first N scenes → train).
- Optional test split can be enabled with --generate_test_split and --test_ratio.
- Keeps ffmpeg extraction & transcode fallback and writes a small log file if requested.
"""

import argparse
import glob
import json
import os
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np
from tqdm import tqdm


def ensure_dir(path):
    """Create a directory (and parents) when it does not exist."""
    os.makedirs(path, exist_ok=True)


def frame_gap_seconds_to_frames(frame_gap_seconds, fps):
    """
    Convert temporal gap (seconds) to a frame step.
    Always returns at least 1 so windows stay valid.
    """
    return max(1, int(round(float(frame_gap_seconds) * float(fps)))) if frame_gap_seconds else 1


def clear_extracted_pngs(out_dir):
    """Remove previously extracted PNGs so reruns stay deterministic."""
    for p in glob.glob(os.path.join(out_dir, "*.png")):
        try:
            os.remove(p)
        except Exception:
            pass

def split_items(items, split_ratio, generate_test_split=False, test_ratio=0.1):
    """
    Partition a shuffled list into train/val/(optional)test.
    Returns (train_items, val_items, test_items, test_enabled_effective).
    """
    n_items = len(items)
    if not generate_test_split:
        n_train = int(n_items * split_ratio)
        return items[:n_train], items[n_train:], [], False

    if n_items < 3:
        print(
            "[WARN] Fewer than 3 items selected; disabling explicit test split and using train/val only."
        )
        n_train = int(n_items * split_ratio)
        return items[:n_train], items[n_train:], [], False

    n_train = int(round(n_items * split_ratio))
    n_train = max(1, min(n_train, n_items - 2))
    n_test = int(round(n_items * test_ratio))
    n_test = max(1, min(n_test, n_items - n_train - 1))
    n_val = n_items - n_train - n_test

    if n_val <= 0:
        if n_train >= n_test and n_train > 1:
            n_train -= 1
        elif n_test > 1:
            n_test -= 1
        n_val = n_items - n_train - n_test

    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    test_items = items[n_train + n_val:]
    return train_items, val_items, test_items, True

def have_ffmpeg():
    try:
        subprocess.run(["ffmpeg","-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run(["ffprobe","-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def extract_with_ffmpeg(video_path, out_dir, fps):
    ensure_dir(out_dir)
    # direct frame dump, ignore decode errors, force gray
    cmd = [
        "ffmpeg","-hide_banner","-loglevel","warning","-y",
        "-err_detect","ignore_err",
        "-i", video_path,
        "-vf", f"fps={fps},format=gray",
        os.path.join(out_dir, "f%05d.png")
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return res.returncode, res.stdout

def transcode_then_extract(video_path, out_dir, fps, tmp_dir):
    ensure_dir(tmp_dir)
    tmp_mp4 = os.path.join(tmp_dir, "tmp_norm.mp4")
    # normalize the stream to yuv420p MP4 first
    cmd_tx = [
        "ffmpeg","-hide_banner","-loglevel","warning","-y",
        "-err_detect","ignore_err",
        "-i", video_path,
        "-map","0:v:0",
        "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
        tmp_mp4
    ]
    res1 = subprocess.run(cmd_tx, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res1.returncode != 0:
        return res1.returncode, "transcode failed:\n"+res1.stdout
    rc2, log2 = extract_with_ffmpeg(tmp_mp4, out_dir, fps)
    try:
        os.remove(tmp_mp4)
    except Exception:
        pass
    return rc2, "transcoded then extract:\n"+log2


def extract_video_frames(video_path, out_dir, fps, prefer_transcode=False):
    """
    Extract grayscale PNGs from a video.
    Strategy:
    - prefer_transcode=True: transcode first, then extract.
    - otherwise: direct extraction, with transcode fallback on failure/empty output.
    Returns (return_code, log_text).
    """
    if prefer_transcode:
        tmpd = os.path.join(out_dir, "_tmp")
        rc, log = transcode_then_extract(video_path, out_dir, fps, tmpd)
        if os.path.exists(tmpd):
            shutil.rmtree(tmpd, ignore_errors=True)
        return rc, log

    rc, log = extract_with_ffmpeg(video_path, out_dir, fps)
    if rc == 0 and glob.glob(os.path.join(out_dir, "*.png")):
        return rc, log

    tmpd = os.path.join(out_dir, "_tmp")
    rc2, log2 = transcode_then_extract(video_path, out_dir, fps, tmpd)
    if os.path.exists(tmpd):
        shutil.rmtree(tmpd, ignore_errors=True)
    return rc2, log + "\n" + log2


def crop_image_file(path, top_frac, lr_frac):
    """Crop PNG at path in-place (top fraction and left/right fractions)."""
    import imageio.v3 as iio
    im = iio.imread(path)
    if im is None:
        return
    H, W = im.shape[:2]
    top = int(round(top_frac * H))
    left = int(round(lr_frac * W))
    right = W - left
    cropped = im[top:, left:right]
    iio.imwrite(path, cropped)

def make_windows(src_dir, dst_dir, win, frame_gap_frames=1, max_windows=None):
    """
    Create windows with equal spacing in frames (frame_gap_frames between consecutive frames in the window).
    Writes seq_{startidx}/f00..f{win-1}.png
    """
    from PIL import Image
    import glob as _g
    created = 0
    ensure_dir(dst_dir)
    frames = sorted(_g.glob(os.path.join(src_dir, "*.png")))
    if len(frames) == 0:
        return 0
    # If gap>1, valid starts need to ensure index + (win-1)*gap < len
    last_start = len(frames) - (win - 1) * frame_gap_frames
    if last_start <= 0:
        return 0
    starts = list(range(0, last_start))
    if max_windows and max_windows > 0 and len(starts) > max_windows:
        # pick evenly spaced starts
        step = len(starts) / float(max_windows)
        starts = [starts[int(round(i * step))] for i in range(max_windows)]
        starts = sorted(set(min(s, last_start-1) for s in starts))
    for si in starts:
        seq_dir = os.path.join(dst_dir, f"seq_{si:05d}")
        ensure_dir(seq_dir)
        for j in range(win):
            idx = si + j * frame_gap_frames
            if idx >= len(frames):
                break
            p = frames[idx]
            img = Image.open(p).convert("L")
            img.save(os.path.join(seq_dir, f"f{j:02d}.png"))
        created += 1
    return created


def collect_videos(folder, extensions):
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder, ext)))
    out = []
    seen = set()
    for p in sorted(files):
        ap = os.path.abspath(p)
        if ap in seen:
            continue
        seen.add(ap)
        out.append(ap)
    return out


def pair_scene_videos(scene, good_videos, bad_videos):
    """
    Returns list of dicts:
      {scene, pair_id, good_path, bad_path, good_stem, bad_stem}
    Pairing policy:
      1) exact basename matches
      2) remaining bad videos pair to first good video as anchor
    """
    out = []
    if not good_videos or not bad_videos:
        return out

    good_by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in good_videos}
    bad_by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in bad_videos}

    used_bad = set()
    shared = sorted(set(good_by_stem.keys()) & set(bad_by_stem.keys()))
    for stem in shared:
        g = good_by_stem[stem]
        b = bad_by_stem[stem]
        b_stem = os.path.splitext(os.path.basename(b))[0]
        out.append(
            {
                "scene": scene,
                "pair_id": f"{scene}__{b_stem}",
                "good_path": g,
                "bad_path": b,
                "good_stem": os.path.splitext(os.path.basename(g))[0],
                "bad_stem": b_stem,
            }
        )
        used_bad.add(b)

    anchor_good = sorted(good_videos)[0]
    for b in sorted(bad_videos):
        if b in used_bad:
            continue
        b_stem = os.path.splitext(os.path.basename(b))[0]
        out.append(
            {
                "scene": scene,
                "pair_id": f"{scene}__{b_stem}",
                "good_path": anchor_good,
                "bad_path": b,
                "good_stem": os.path.splitext(os.path.basename(anchor_good))[0],
                "bad_stem": b_stem,
            }
        )
    return out


def build_scene_pairs(dataset_root, extensions):
    scene_pairs = []
    scene_names = []
    for scene in sorted(os.listdir(dataset_root)):
        scene_dir = os.path.join(dataset_root, scene)
        if not os.path.isdir(scene_dir):
            continue
        good_dir = os.path.join(scene_dir, "good")
        bad_dir = os.path.join(scene_dir, "bad")
        if not (os.path.isdir(good_dir) and os.path.isdir(bad_dir)):
            continue
        good_videos = collect_videos(good_dir, extensions)
        bad_videos = collect_videos(bad_dir, extensions)
        if not good_videos or not bad_videos:
            continue
        pairs = pair_scene_videos(scene, good_videos, bad_videos)
        if pairs:
            scene_pairs.extend(pairs)
            scene_names.append(scene)
    return sorted(set(scene_names)), scene_pairs


def extract_single_video(video_path, out_dir, args):
    """
    Extract one video into out_dir as grayscale PNGs + crop in place.
    Returns (ok, kept_frames, effective_fps, log_text)
    """
    ensure_dir(out_dir)
    clear_extracted_pngs(out_dir)
    rc, log = extract_video_frames(
        video_path=video_path,
        out_dir=out_dir,
        fps=args.fps,
        prefer_transcode=args.prefer_transcode,
    )

    if rc != 0:
        return False, 0, float(args.fps or 25), log

    kept = len(sorted(glob.glob(os.path.join(out_dir, "*.png"))))
    if kept <= 0:
        return False, 0, float(args.fps or 25), f"No frames extracted.\n{log}"

    for fn in sorted(glob.glob(os.path.join(out_dir, "*.png"))):
        try:
            crop_image_file(fn, args.crop_top_frac, args.crop_lr_frac)
        except Exception as e:
            log += f"\n[crop error] {fn}: {e}"

    eff_fps = float(args.fps or 25)
    return True, kept, eff_fps, log


def _read_center_gray(seq_dir, win):
    center_name = f"f{int(win // 2):02d}.png"
    p = os.path.join(seq_dir, center_name)
    if not os.path.isfile(p):
        frames = sorted(glob.glob(os.path.join(seq_dir, "*.png")))
        if not frames:
            return None
        p = frames[len(frames) // 2]
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return img.astype(np.float32) / 255.0


def _load_manual_gain_map(gain_maps_root, scene, bad_stem, fallback_direction="correction"):
    """
    Load map from:
      <gain_maps_root>/<scene>/<bad_stem>.npz
    Expected keys:
      gain (required), mask (optional), direction (optional)
    """
    if not gain_maps_root:
        return None
    path = os.path.join(gain_maps_root, scene, f"{bad_stem}.npz")
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=True) as data:
            if "gain" not in data:
                return None
            gain = np.asarray(data["gain"], dtype=np.float32)
            mask = np.asarray(data["mask"], dtype=np.float32) if "mask" in data else None
            direction = fallback_direction
            if "direction" in data:
                raw = data["direction"]
                try:
                    direction = str(raw.reshape(-1)[0]).strip().lower()
                except Exception:
                    direction = fallback_direction
    except Exception:
        return None

    gain = np.squeeze(gain)
    if gain.ndim != 2:
        return None
    if mask is not None:
        mask = np.squeeze(mask)
        if mask.ndim != 2:
            mask = None
    if direction not in ("correction", "degradation"):
        direction = fallback_direction
    return {"gain": gain.astype(np.float32), "mask": mask, "direction": direction, "path": path}


def _to_degradation_gain(gain_map, direction):
    if direction == "correction":
        return (1.0 / np.clip(gain_map, 1e-4, None)).astype(np.float32)
    return gain_map.astype(np.float32)


def write_degrade_gt_for_pair(out_dir, split, pair_id, win, gain_map, gain_mask, dtype="float16"):
    """
    Writes per-window center.npz files to:
      out_dir/windows/<split>/degrade_gt/<pair_id>/seq_*/center.npz
    using good/bad center frames from paired windows.
    """
    good_base = os.path.join(out_dir, "windows", split, "good", pair_id)
    bad_base = os.path.join(out_dir, "windows", split, "bad", pair_id)
    gt_base = os.path.join(out_dir, "windows", split, "degrade_gt", pair_id)
    ensure_dir(gt_base)

    good_seqs = {
        os.path.basename(d): d for d in sorted(glob.glob(os.path.join(good_base, "seq_*")))
        if os.path.isdir(d)
    }
    bad_seqs = {
        os.path.basename(d): d for d in sorted(glob.glob(os.path.join(bad_base, "seq_*")))
        if os.path.isdir(d)
    }
    shared = sorted(set(good_seqs.keys()) & set(bad_seqs.keys()))
    if not shared:
        return 0

    np_dtype = np.float16 if str(dtype).lower() == "float16" else np.float32
    written = 0
    for name in shared:
        g = _read_center_gray(good_seqs[name], win=win)
        b = _read_center_gray(bad_seqs[name], win=win)
        if g is None or b is None:
            continue
        if g.shape != b.shape:
            g = cv2.resize(g, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        h, w = b.shape

        gain = gain_map
        mask = gain_mask
        if gain.shape != (h, w):
            gain = cv2.resize(gain, (w, h), interpolation=cv2.INTER_LINEAR)
        if mask is None:
            mask_resized = np.ones((h, w), dtype=np.float32)
        else:
            mask_resized = mask
            if mask_resized.shape != (h, w):
                mask_resized = cv2.resize(mask_resized, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_resized = np.clip(mask_resized.astype(np.float32), 0.0, 1.0)

        delta = (b - g).astype(np.float32)
        seq_gt_dir = os.path.join(gt_base, name)
        ensure_dir(seq_gt_dir)
        np.savez_compressed(
            os.path.join(seq_gt_dir, "center.npz"),
            gain=gain.astype(np_dtype),
            delta=delta.astype(np_dtype),
            mask=mask_resized.astype(np_dtype),
        )
        written += 1
    return written

def process_videos_list(videos, out_base_frames, out_base_windows, args, tag, scene_name=None):
    """
    Extract/crop frames and create windows for a list of videos.
    Output structure:
      <out_base_frames>/<video_stem>/f00001.png...
      <out_base_windows>/<video_stem>/seq_XXXXX/f00.png...
    """
    # Kept for call-site compatibility and easier tracing in future logs.
    _ = tag, scene_name

    total_windows = 0
    log_lines = []
    total_kept = 0
    eff_fps = args.fps or 25

    for v in sorted(videos):
        # Per-video subfolder avoids filename collisions.
        vid_name = os.path.splitext(os.path.basename(v))[0]
        out_dir = os.path.join(out_base_frames, vid_name)
        ensure_dir(out_dir)

        ok, kept, eff_fps_video, log = extract_single_video(v, out_dir, args)
        if not ok:
            log_lines.append(f"[FAIL] {v}\n{log}\n")
            continue

        total_kept += kept
        eff_fps = eff_fps_video
        log_lines.append(f"[OK] {v} (kept {kept})\n{log}\n")

        # Create windows for this video inside out_base_windows/<video_stem>.
        win_out = os.path.join(out_base_windows, vid_name)
        ensure_dir(win_out)
        frame_gap_frames = frame_gap_seconds_to_frames(args.frame_gap_seconds, eff_fps_video)
        created = make_windows(
            out_dir,
            win_out,
            args.win,
            frame_gap_frames=frame_gap_frames,
            max_windows=args.max_windows_per_video,
        )
        total_windows += created or 0

    return total_kept, eff_fps, total_windows, log_lines


def process_pairs_in_split(pairs, split, args):
    """
    Paired output mode (EchoNet-like layout):
      out_dir/frames/<split>/{good,bad}/<pair_id>/f00000.png...
      out_dir/windows/<split>/{good,bad}/<pair_id>/seq_XXXXX/f00.png...
      out_dir/windows/<split>/degrade_gt/<pair_id>/seq_XXXXX/center.npz  (if gain map exists)
    """
    total_windows = 0
    total_gt = 0
    log_lines = []

    # Cache extracted good videos because one anchor "good" video can pair with many bad videos.
    cache = {}  # source_video_path -> {"frames": dir, "windows": dir, "fps": float}

    for p in tqdm(pairs, desc=f"pairs:{split}"):
        pair_id = p["pair_id"]
        scene = p["scene"]
        good_path = p["good_path"]
        bad_path = p["bad_path"]
        bad_stem = p["bad_stem"]

        out_good_frames = os.path.join(args.out_dir, "frames", split, "good", pair_id)
        out_bad_frames = os.path.join(args.out_dir, "frames", split, "bad", pair_id)
        out_good_windows = os.path.join(args.out_dir, "windows", split, "good", pair_id)
        out_bad_windows = os.path.join(args.out_dir, "windows", split, "bad", pair_id)
        ensure_dir(out_good_frames)
        ensure_dir(out_bad_frames)
        ensure_dir(out_good_windows)
        ensure_dir(out_bad_windows)

        ok_good = False
        ok_bad = False
        fps_good = float(args.fps or 25)
        fps_bad = float(args.fps or 25)

        # Good side (can be reused by cache if same anchor good appears multiple times)
        if good_path in cache:
            src = cache[good_path]
            shutil.rmtree(out_good_frames, ignore_errors=True)
            shutil.rmtree(out_good_windows, ignore_errors=True)
            ensure_dir(out_good_frames)
            ensure_dir(out_good_windows)
            shutil.copytree(src["frames"], out_good_frames, dirs_exist_ok=True)
            shutil.copytree(src["windows"], out_good_windows, dirs_exist_ok=True)
            fps_good = float(src["fps"])
            ok_good = True
            n_windows_good = len(
                [d for d in glob.glob(os.path.join(out_good_windows, "seq_*")) if os.path.isdir(d)]
            )
        else:
            ok_good, _kept_good, fps_good, log_good = extract_single_video(good_path, out_good_frames, args)
            if not ok_good:
                log_lines.append(f"[FAIL][{split}] {pair_id} good={good_path}\n{log_good}\n")
            frame_gap_frames_good = frame_gap_seconds_to_frames(args.frame_gap_seconds, fps_good)
            n_windows_good = make_windows(
                out_good_frames,
                out_good_windows,
                args.win,
                frame_gap_frames=frame_gap_frames_good,
                max_windows=args.max_windows_per_video,
            ) if ok_good else 0
            if ok_good:
                cache[good_path] = {
                    "frames": out_good_frames,
                    "windows": out_good_windows,
                    "fps": float(fps_good),
                }

        # Bad side
        ok_bad, _kept_bad, fps_bad, log_bad = extract_single_video(bad_path, out_bad_frames, args)
        if not ok_bad:
            log_lines.append(f"[FAIL][{split}] {pair_id} bad={bad_path}\n{log_bad}\n")
        frame_gap_frames_bad = frame_gap_seconds_to_frames(args.frame_gap_seconds, fps_bad)
        n_windows_bad = make_windows(
            out_bad_frames,
            out_bad_windows,
            args.win,
            frame_gap_frames=frame_gap_frames_bad,
            max_windows=args.max_windows_per_video,
        ) if ok_bad else 0

        pair_windows = min(int(n_windows_good), int(n_windows_bad))
        total_windows += pair_windows

        # Pair-level meta
        meta_dir = os.path.join(args.out_dir, "meta", split)
        ensure_dir(meta_dir)
        pair_meta = {
            "pair_id": pair_id,
            "scene": scene,
            "good_path": good_path,
            "bad_path": bad_path,
            "windows_good": int(n_windows_good),
            "windows_bad": int(n_windows_bad),
            "windows_paired": int(pair_windows),
            "fps_good": float(fps_good),
            "fps_bad": float(fps_bad),
        }

        # Optional manual gain-map import -> write degrade_gt for paired windows
        gt_written = 0
        gain_obj = _load_manual_gain_map(
            gain_maps_root=args.gain_maps_root,
            scene=scene,
            bad_stem=bad_stem,
            fallback_direction=args.gain_map_direction,
        )
        if gain_obj is not None and ok_good and ok_bad:
            gain_deg = _to_degradation_gain(gain_obj["gain"], gain_obj["direction"])
            gain_mask = gain_obj["mask"]
            gt_written = write_degrade_gt_for_pair(
                out_dir=args.out_dir,
                split=split,
                pair_id=pair_id,
                win=args.win,
                gain_map=gain_deg,
                gain_mask=gain_mask,
                dtype=args.degrade_gt_dtype,
            )
            total_gt += int(gt_written)
            pair_meta["gain_map_path"] = gain_obj["path"]
            pair_meta["gain_map_direction"] = gain_obj["direction"]
        else:
            pair_meta["gain_map_path"] = None
            pair_meta["gain_map_direction"] = None
        pair_meta["degrade_gt_written"] = int(gt_written)

        with open(os.path.join(meta_dir, f"{pair_id}.json"), "w", encoding="utf-8") as f:
            json.dump(pair_meta, f, indent=2)

    return total_windows, total_gt, log_lines

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", required=False, help="Flat video dir (kept for compatibility)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--win", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1337, help="Random seed used for split shuffling.")
    ap.add_argument("--split_ratio", type=float, default=0.8)
    ap.add_argument("--generate_test_split", action="store_true",
                    help="Enable explicit train/val/test split instead of train/val only.")
    ap.add_argument("--test_ratio", type=float, default=0.1,
                    help="Test split ratio used when --generate_test_split is enabled.")
    ap.add_argument("--extensions", nargs="*", default=["*.mp4","*.avi","*.mov","*.mkv","*.mpg","*.mpeg","*.m4v"])
    ap.add_argument("--log", type=str, default=None)
    ap.add_argument("--dataset_root", type=str, default=None,
                    help="If set, use dataset_root/scene_###/{good,bad} structure.")
    ap.add_argument(
        "--layout",
        choices=("paired", "legacy"),
        default="paired",
        help="dataset_root mode layout: paired (EchoNet-like) or legacy (scene/side extraction).",
    )
    ap.add_argument(
        "--gain_maps_root",
        type=str,
        default=None,
        help="Optional root with manual gain maps at <gain_maps_root>/<scene>/<bad_stem>.npz.",
    )
    ap.add_argument(
        "--gain_map_direction",
        choices=("correction", "degradation"),
        default="correction",
        help="Fallback direction if gain map npz has no 'direction' key.",
    )
    ap.add_argument(
        "--degrade_gt_dtype",
        choices=("float16", "float32"),
        default="float16",
        help="dtype for saved degrade_gt gain/delta/mask npz arrays.",
    )
    ap.add_argument("--crop_top_frac", type=float, default=0) #0.20)
    ap.add_argument("--crop_lr_frac", type=float, default=0) #0.10)
    ap.add_argument("--frame_gap_seconds", type=float, default=0.25)
    ap.add_argument("--max_windows_per_video", type=int, default=0,
                    help="0=all, >0 cap windows per video")
    ap.add_argument("--prefer_transcode", action="store_true",
                    help="If set, transcode first for better compatibility (slower).")

    args = ap.parse_args()
    random.seed(int(args.seed))

    if args.dataset_root and args.layout == "paired" and not args.gain_maps_root:
        args.gain_maps_root = os.path.join(args.dataset_root, "gain_maps")

    if not (0.0 < float(args.split_ratio) < 1.0):
        print("--split_ratio must be in (0,1)", file=sys.stderr)
        sys.exit(1)
    if args.generate_test_split:
        if not (0.0 <= float(args.test_ratio) < 1.0):
            print("--test_ratio must be in [0,1) when --generate_test_split is enabled", file=sys.stderr)
            sys.exit(1)
        if float(args.split_ratio) + float(args.test_ratio) >= 1.0:
            print("split_ratio + test_ratio must be < 1.0 when generating a test split", file=sys.stderr)
            sys.exit(1)

    if not have_ffmpeg():
        print("ffmpeg and ffprobe not found on PATH. Install ffmpeg.", file=sys.stderr)
        sys.exit(1)

    frames_train = os.path.join(args.out_dir, "frames", "train")
    frames_val   = os.path.join(args.out_dir, "frames", "val")
    frames_test  = os.path.join(args.out_dir, "frames", "test")
    win_train    = os.path.join(args.out_dir, "windows", "train")
    win_val      = os.path.join(args.out_dir, "windows", "val")
    win_test     = os.path.join(args.out_dir, "windows", "test")
    dirs_to_create = [frames_train, frames_val, win_train, win_val]
    if args.generate_test_split:
        dirs_to_create.extend([frames_test, win_test])
    for d in dirs_to_create:
        ensure_dir(d)

    log_all = []
    total_windows_train = 0
    total_windows_val = 0
    total_windows_test = 0
    total_gt_train = 0
    total_gt_val = 0
    total_gt_test = 0
    test_split_effective = False

    if args.dataset_root:
        scene_names, scene_pairs = build_scene_pairs(args.dataset_root, args.extensions)
        if len(scene_names) == 0 or len(scene_pairs) == 0:
            print("No paired good/bad videos found under dataset_root scenes.", file=sys.stderr)
            sys.exit(1)
        random.shuffle(scene_names)
        train_scenes, val_scenes, test_scenes, test_enabled = split_items(
            scene_names,
            split_ratio=float(args.split_ratio),
            generate_test_split=bool(args.generate_test_split),
            test_ratio=float(args.test_ratio),
        )
        test_split_effective = bool(test_enabled)

        split_scene_map = [("train", set(train_scenes)), ("val", set(val_scenes))]
        if test_enabled:
            split_scene_map.append(("test", set(test_scenes)))

        if args.layout == "paired":
            print("[INFO] dataset_root mode: paired EchoNet-like layout")
            if args.gain_maps_root:
                print(f"[INFO] gain maps root: {args.gain_maps_root}")
            for split, scene_set in split_scene_map:
                pairs = [p for p in scene_pairs if p["scene"] in scene_set]
                if not pairs:
                    continue
                n_windows, n_gt, logs = process_pairs_in_split(pairs, split, args)
                log_all.extend(logs)
                print(f"[{split}] pairs={len(pairs)} windows={n_windows} degrade_gt={n_gt}")
                if split == "train":
                    total_windows_train += n_windows
                    total_gt_train += n_gt
                elif split == "val":
                    total_windows_val += n_windows
                    total_gt_val += n_gt
                else:
                    total_windows_test += n_windows
                    total_gt_test += n_gt
        else:
            # Legacy scene/side extraction path (backward compatible)
            print("[INFO] dataset_root mode: legacy scene/side layout")
            for split, scene_set in split_scene_map:
                for scene in tqdm(sorted(scene_set), desc=f"scenes:{split}"):
                    scene_dir = os.path.join(args.dataset_root, scene)
                    scene_windows = 0
                    for side in ("good", "bad"):
                        side_dir = os.path.join(scene_dir, side)
                        if not os.path.isdir(side_dir):
                            continue
                        vids = collect_videos(side_dir, args.extensions)
                        if len(vids) == 0:
                            continue
                        out_base_frames = os.path.join(args.out_dir, "frames", split, side, scene)
                        out_base_windows = os.path.join(args.out_dir, "windows", split, side, scene)
                        ensure_dir(out_base_frames); ensure_dir(out_base_windows)
                        kept, eff_fps, n_windows, log_lines = process_videos_list(
                            vids, out_base_frames, out_base_windows, args, f"{scene}/{side}", scene
                        )
                        scene_windows += n_windows
                        with open(os.path.join(out_base_frames, "_meta.json"), "w", encoding="utf-8") as f:
                            json.dump({"effective_fps": float(eff_fps)}, f)
                        log_all.extend(log_lines)
                    print(f"[{split}] {scene}: {scene_windows} windows")
                    if split == "train":
                        total_windows_train += scene_windows
                    elif split == "val":
                        total_windows_val += scene_windows
                    else:
                        total_windows_test += scene_windows
    else:
        # legacy flat video_dir behavior (keeps previous behavior)
        if not args.video_dir:
            print("Provide --video_dir or --dataset_root", file=sys.stderr)
            sys.exit(1)
        videos = []
        for pat in args.extensions:
            videos.extend(sorted(glob.glob(os.path.join(args.video_dir, pat))))
        if len(videos) == 0:
            print("No videos found.", file=sys.stderr)
            sys.exit(1)
        vids_train, vids_val, vids_test, test_enabled = split_items(
            videos,
            split_ratio=float(args.split_ratio),
            generate_test_split=bool(args.generate_test_split),
            test_ratio=float(args.test_ratio),
        )
        test_split_effective = bool(test_enabled)
        # process sets
        _, _, total_windows_train, logs1 = process_videos_list(vids_train, frames_train, win_train, args, "train")
        _, _, total_windows_val, logs2 = process_videos_list(vids_val, frames_val, win_val, args, "val")
        log_all.extend(logs1); log_all.extend(logs2)
        if test_enabled:
            _, _, total_windows_test, logs3 = process_videos_list(vids_test, frames_test, win_test, args, "test")
            log_all.extend(logs3)
        else:
            total_windows_test = 0

    if args.log:
        with open(args.log, "w", encoding="utf-8") as f:
            f.write("\n".join(log_all))

    print("\n=== Window summary ===")
    print(f"Train windows: {total_windows_train}")
    print(f"Val windows:   {total_windows_val}")
    if test_split_effective:
        print(f"Test windows:  {total_windows_test}")
    print(f"Total:         {total_windows_train + total_windows_val + total_windows_test}")
    total_gt = total_gt_train + total_gt_val + total_gt_test
    if total_gt > 0 or (args.dataset_root and args.layout == "paired"):
        print("\n=== degrade_gt summary ===")
        print(f"Train degrade_gt: {total_gt_train}")
        print(f"Val degrade_gt:   {total_gt_val}")
        if test_split_effective:
            print(f"Test degrade_gt:  {total_gt_test}")
        print(f"Total degrade_gt: {total_gt}")

    print("Done.")

if __name__ == "__main__":
    main()
