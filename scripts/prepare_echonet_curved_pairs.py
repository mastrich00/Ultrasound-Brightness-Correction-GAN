#!/usr/bin/env python3
"""
Create paired EchoNet data with synthetic curved-TGC/gain degradations.

Output modes:
- windows: paired temporal windows for WindowDataset
  out_dir/windows/{train,val,test}/{good,bad}/<video_id>/seq_XXXXX/f00.png..f{win-1}.png
- clips: full paired videos for testing/inference
  out_dir/clips/{train,val,test}/{good,bad}/<video_id>.mp4
- both: write both structures
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
from tqdm import tqdm

TGC_SLIDER_BANDS = 8


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _largest_component(mask_u8: np.ndarray) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return mask_u8
    k = int(1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == k).astype(np.uint8)


def _sample_indices(n: int, count: int) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=np.int32)
    count = max(1, min(int(count), n))
    return np.linspace(0, n - 1, num=count, dtype=np.int32)


def _build_static_cone_mask(frames_u8: np.ndarray, sample_count: int = 25) -> np.ndarray:
    """
    Build one robust binary cone mask for a video using sampled frames.
    """
    if frames_u8.ndim != 3:
        raise ValueError(f"Expected frames [T,H,W], got {frames_u8.shape}")
    t, h, w = frames_u8.shape
    idxs = _sample_indices(t, sample_count)
    fg_stack = []

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for idx in idxs:
        img = frames_u8[int(idx)].astype(np.float32) / 255.0
        sm = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0, sigmaY=1.0)
        pos = sm[sm > 0.0]
        if pos.size > 0:
            p95 = float(np.percentile(pos, 95))
            thr = max(2.0 / 255.0, 0.03 * p95)
        else:
            thr = 2.0 / 255.0
        fg = (sm > thr).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3)
        fg = _largest_component(fg)
        fg_stack.append(fg)

    if not fg_stack:
        return np.ones((h, w), dtype=np.uint8)

    # Keep pixels present in a meaningful fraction of sampled frames.
    vote = np.mean(np.stack(fg_stack, axis=0), axis=0)
    mask = (vote > 0.20).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    mask = _largest_component(mask)
    if int(mask.sum()) < max(32, (h * w) // 40):
        # Conservative fallback: nonzero support over time.
        nz = (frames_u8 > 0).mean(axis=0)
        mask = (nz > 0.08).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
        mask = _largest_component(mask)
    if int(mask.sum()) == 0:
        mask = np.ones((h, w), dtype=np.uint8)
    return mask


def _build_soft_mask(mask_u8: np.ndarray) -> np.ndarray:
    """
    Convert binary mask to soft [0,1] blend mask with smooth boundaries.
    """
    mask_u8 = (mask_u8 > 0).astype(np.uint8)
    dist_in = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 3)
    dist_out = cv2.distanceTransform((1 - mask_u8).astype(np.uint8), cv2.DIST_L2, 3)
    soft = dist_in / (dist_in + dist_out + 1e-6)
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


def _estimate_apex(mask_u8: np.ndarray) -> tuple[float, float]:
    """
    Estimate curved-transducer apex from cone boundaries.
    Fallback: center-x with y slightly above top non-empty row.
    """
    h, w = mask_u8.shape
    ys, xs = np.where(mask_u8 > 0)
    if ys.size == 0:
        return float(0.5 * (w - 1)), float(-0.20 * h)

    y_min = int(ys.min())
    y_max = int(ys.max())
    scan_stop = min(h - 1, y_min + max(10, int(0.45 * (y_max - y_min + 1))))

    row_y, row_left, row_right = [], [], []
    for y in range(y_min, scan_stop + 1):
        cols = np.where(mask_u8[y] > 0)[0]
        if cols.size < 4:
            continue
        row_y.append(float(y))
        row_left.append(float(cols.min()))
        row_right.append(float(cols.max()))

    if len(row_y) >= 6:
        yv = np.array(row_y, dtype=np.float32)
        xl = np.array(row_left, dtype=np.float32)
        xr = np.array(row_right, dtype=np.float32)
        m_l, b_l = np.polyfit(yv, xl, 1)
        m_r, b_r = np.polyfit(yv, xr, 1)
        denom = float(m_l - m_r)
        if abs(denom) > 1e-6:
            y0 = float((b_r - b_l) / denom)
            x0 = float(m_l * y0 + b_l)
            valid = np.isfinite(x0) and np.isfinite(y0)
            if valid and (-0.75 * h <= y0 <= y_min + 0.25 * h) and (-0.50 * w <= x0 <= 1.50 * w):
                return x0, y0

    # Fallback from top rows.
    top_rows = []
    for y in range(y_min, min(h, y_min + 8)):
        cols = np.where(mask_u8[y] > 0)[0]
        if cols.size > 0:
            top_rows.append(float(0.5 * (cols.min() + cols.max())))
    x0 = float(np.mean(top_rows)) if top_rows else float(0.5 * (w - 1))
    y0 = float(y_min - 0.20 * h)
    return x0, y0


def _radial_depth_map(mask_u8: np.ndarray, apex_xy: tuple[float, float]) -> np.ndarray:
    h, w = mask_u8.shape
    x0, y0 = apex_xy
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    rr = np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2)
    valid = mask_u8 > 0
    if np.count_nonzero(valid) < 16:
        depth = (yy / max(1.0, float(h - 1))).astype(np.float32)
        return np.clip(depth, 0.0, 1.0)
    r_min = float(rr[valid].min())
    r_max = float(rr[valid].max())
    if r_max <= r_min + 1e-6:
        depth = (yy / max(1.0, float(h - 1))).astype(np.float32)
        return np.clip(depth, 0.0, 1.0)
    depth = (rr - r_min) / (r_max - r_min + 1e-6)
    return np.clip(depth, 0.0, 1.0).astype(np.float32)


def _build_severity_schedule(
    n_items: int, severity_weights: tuple[float, float, float], rng: random.Random
) -> list[str]:
    """
    Build a near-exact severity assignment list according to weights.
    """
    labels = ("mild", "medium", "strong")
    w = np.array(severity_weights, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    if float(w.sum()) <= 0.0:
        w = np.array([1.0, 1.0, 4.0], dtype=np.float64)
    p = w / w.sum()

    target = p * float(n_items)
    base = np.floor(target).astype(np.int32)
    remain = int(n_items - int(base.sum()))
    frac_order = np.argsort(-(target - base))
    for i in range(remain):
        base[int(frac_order[i % len(frac_order)])] += 1

    schedule: list[str] = []
    for label, cnt in zip(labels, base):
        schedule.extend([label] * int(cnt))
    rng.shuffle(schedule)
    return schedule


def _sample_global_gain(rng: random.Random, severity: str) -> float:
    if severity == "mild":
        return float(rng.uniform(0.90, 1.10))
    if severity == "medium":
        return float(rng.uniform(0.80, 1.20))
    # strong
    return float(rng.uniform(0.68, 1.32))


def _sample_band_profile(rng: random.Random, severity: str) -> np.ndarray:
    """
    Sample explicit per-band gains so curved TGC bands are clearly visible.
    Uses 8 bands to mirror the 8 hardware TGC sliders.
    """
    n_bands = int(TGC_SLIDER_BANDS)

    if severity == "mild":
        trend_amp = rng.uniform(0.10, 0.18)
        osc_amp = rng.uniform(0.07, 0.12)
        jitter = rng.uniform(0.02, 0.04)
        min_peak = 0.14
        min_step = 0.035
    elif severity == "medium":
        trend_amp = rng.uniform(0.16, 0.30)
        osc_amp = rng.uniform(0.12, 0.20)
        jitter = rng.uniform(0.03, 0.06)
        min_peak = 0.22
        min_step = 0.055
    else:
        trend_amp = rng.uniform(0.24, 0.42)
        osc_amp = rng.uniform(0.20, 0.34)
        jitter = rng.uniform(0.05, 0.09)
        min_peak = 0.32
        min_step = 0.080

    base = rng.uniform(0.94, 1.06)
    slope = rng.choice([-1.0, 1.0]) * trend_amp
    freq = rng.uniform(1.6, 2.8)
    phase = rng.uniform(0.0, 2.0 * float(np.pi))

    vals = []
    for bi in range(n_bands):
        depth = (bi + 0.5) / float(n_bands)
        osc = float(np.sin(2.0 * float(np.pi) * freq * depth + phase))
        gain = base + slope * (2.0 * depth - 1.0) + osc_amp * osc + rng.uniform(-jitter, jitter)
        vals.append(gain)

    out = np.array(vals, dtype=np.float32)
    if float(np.max(np.abs(np.diff(out)))) < min_step:
        # Force visible inter-band contrast so U-shaped bands are actually apparent.
        out = out + (0.75 * min_step) * np.array(
            [1.0 if (i % 2 == 0) else -1.0 for i in range(n_bands)], dtype=np.float32
        )

    out = np.clip(out, 0.55, 1.75)
    if float(np.max(np.abs(out - 1.0))) < min_peak:
        # Guarantee non-trivial per-video degradation with both bright and dark bands.
        idx_hi = rng.randrange(n_bands)
        idx_lo = int((idx_hi + n_bands // 2) % n_bands)
        out[idx_hi] = np.clip(1.0 + min_peak, 0.55, 1.75)
        out[idx_lo] = np.clip(1.0 - min_peak, 0.55, 1.75)
    return out.astype(np.float32)


def _synth_bad_frame(
    good_u8: np.ndarray,
    effective_gain: np.ndarray,
) -> np.ndarray:
    good = good_u8.astype(np.float32) / 255.0
    delta = effective_gain - 1.0
    # Add a small pedestal term so banding remains visible in low-intensity tissue.
    bad = good * effective_gain + 0.10 * delta
    bad = np.clip(bad, 0.0, 1.0)
    return (bad * 255.0 + 0.5).astype(np.uint8)


def _build_degradation_maps(
    soft_mask: np.ndarray,
    depth_map: np.ndarray,
    global_gain: float,
    band_gains: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_bands = int(band_gains.shape[0])
    band_idx = np.floor(depth_map * n_bands).astype(np.int32)
    band_idx = np.clip(band_idx, 0, n_bands - 1)
    profile = band_gains[band_idx]
    gain_map = np.clip(global_gain * profile, 0.6, 1.6).astype(np.float32)
    effective_gain = (1.0 + soft_mask * (gain_map - 1.0)).astype(np.float32)
    return gain_map, effective_gain


def _read_video_gray(video_path: Path) -> tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 1e-6:
        fps = 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.astype(np.uint8, copy=False)
        frames.append(gray)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from: {video_path}")
    return np.stack(frames, axis=0), fps


def _select_window_starts(total_frames: int, win: int, gap_frames: int, max_windows: int) -> list[int]:
    last_start = total_frames - (win - 1) * gap_frames
    if last_start <= 0:
        return []
    starts = list(range(0, last_start))
    if max_windows > 0 and len(starts) > max_windows:
        idxs = np.linspace(0, len(starts) - 1, num=max_windows, dtype=np.int32)
        starts = sorted({starts[int(i)] for i in idxs})
    return starts


def _writer_codecs(preferred_codec: str) -> list[str]:
    pref = (preferred_codec or "mp4v").strip()[:4]
    candidates: list[str] = []
    for code in (pref, "mp4v", "avc1", "XVID", "MJPG"):
        if len(code) == 4 and code not in candidates:
            candidates.append(code)
    return candidates


def _write_gray_video_u8(
    output_path: Path,
    frames_u8: np.ndarray,
    fps: float,
    preferred_codec: str = "mp4v",
) -> str:
    if frames_u8.ndim != 3:
        raise ValueError(f"Expected frames [T,H,W], got {frames_u8.shape}")
    if frames_u8.shape[0] <= 0:
        raise ValueError("No frames to write.")

    t, h, w = frames_u8.shape
    fps_v = float(fps) if np.isfinite(fps) and fps > 0 else 25.0
    _ensure_dir(output_path.parent)

    writer = None
    used_codec = None
    for code in _writer_codecs(preferred_codec):
        candidate = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*code),
            fps_v,
            (w, h),
            True,
        )
        if candidate.isOpened():
            writer = candidate
            used_codec = code
            break
        candidate.release()

    if writer is None:
        raise RuntimeError(f"Failed to open video writer for: {output_path}")

    try:
        for i in range(t):
            bgr = cv2.cvtColor(frames_u8[i], cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()

    return str(used_codec or preferred_codec)


@dataclass
class VideoProcessStats:
    windows_written: int
    clips_written: int
    degrade_gt_written: int
    bg_abs_diff_mean: float
    inside_abs_diff_mean: float
    mask_fraction: float
    severity: str


def _process_video(
    video_path: Path,
    split: str,
    out_dir: Path,
    win: int,
    frame_gap_seconds: float,
    max_windows_per_video: int,
    output_mode: str,
    clip_ext: str,
    clip_codec: str,
    severity: str,
    rng: random.Random,
) -> VideoProcessStats:
    vid = video_path.stem
    frames_u8, fps = _read_video_gray(video_path)
    t, h, w = frames_u8.shape

    mask = _build_static_cone_mask(frames_u8)
    soft_mask = _build_soft_mask(mask)
    apex = _estimate_apex(mask)
    depth = _radial_depth_map(mask, apex)

    global_gain = _sample_global_gain(rng, severity)
    band_gains = _sample_band_profile(rng, severity=severity)
    gain_map, effective_gain = _build_degradation_maps(
        soft_mask=soft_mask,
        depth_map=depth,
        global_gain=global_gain,
        band_gains=band_gains,
    )

    bad_frames = np.empty_like(frames_u8)
    bg_diffs = []
    in_diffs = []
    bg = (1.0 - soft_mask).astype(np.float32)
    fg = soft_mask.astype(np.float32)
    for i in range(t):
        bad = _synth_bad_frame(
            good_u8=frames_u8[i],
            effective_gain=effective_gain,
        )
        bad_frames[i] = bad
        diff = np.abs((bad.astype(np.float32) - frames_u8[i].astype(np.float32)) / 255.0)
        bg_denom = float(bg.sum()) + 1e-6
        in_denom = float(fg.sum()) + 1e-6
        bg_diffs.append(float((diff * bg).sum() / bg_denom))
        in_diffs.append(float((diff * fg).sum() / in_denom))

    wants_windows = output_mode in ("windows", "both")
    wants_clips = output_mode in ("clips", "both")

    n_windows_written = 0
    n_clips_written = 0
    n_gt_written = 0

    if wants_windows:
        gap_frames = max(1, int(round(frame_gap_seconds * fps)))
        starts = _select_window_starts(
            total_frames=t,
            win=win,
            gap_frames=gap_frames,
            max_windows=max_windows_per_video,
        )

        good_base = out_dir / "windows" / split / "good" / vid
        bad_base = out_dir / "windows" / split / "bad" / vid
        gt_base = out_dir / "windows" / split / "degrade_gt" / vid
        _ensure_dir(good_base)
        _ensure_dir(bad_base)
        _ensure_dir(gt_base)

        center = int(win // 2)
        for s in starts:
            seq_name = f"seq_{int(s):05d}"
            seq_good = good_base / seq_name
            seq_bad = bad_base / seq_name
            seq_gt = gt_base / seq_name
            _ensure_dir(seq_good)
            _ensure_dir(seq_bad)
            _ensure_dir(seq_gt)
            for j in range(win):
                idx = int(s + j * gap_frames)
                good_path = seq_good / f"f{j:02d}.png"
                bad_path = seq_bad / f"f{j:02d}.png"
                ok1 = cv2.imwrite(str(good_path), frames_u8[idx])
                ok2 = cv2.imwrite(str(bad_path), bad_frames[idx])
                if not ok1 or not ok2:
                    raise RuntimeError(f"Failed to write output frame for {video_path} at idx={idx}")

            center_idx = int(s + center * gap_frames)
            center_good = frames_u8[center_idx].astype(np.float32) / 255.0
            center_bad = bad_frames[center_idx].astype(np.float32) / 255.0
            delta_map = (center_bad - center_good).astype(np.float32)
            gt_path = seq_gt / "center.npz"
            np.savez_compressed(
                str(gt_path),
                gain=effective_gain.astype(np.float16),
                delta=delta_map.astype(np.float16),
                mask=soft_mask.astype(np.float16),
            )
            n_gt_written += 1
            n_windows_written += 1
    else:
        gap_frames = 0

    clip_codec_used: Optional[dict[str, str]] = None
    if wants_clips:
        ext = str(clip_ext).strip().lower().lstrip(".")
        if not ext:
            ext = "mp4"
        good_clip = out_dir / "clips" / split / "good" / f"{vid}.{ext}"
        bad_clip = out_dir / "clips" / split / "bad" / f"{vid}.{ext}"
        gt_clip = out_dir / "clips" / split / "degrade_gt" / f"{vid}.npz"
        _ensure_dir(gt_clip.parent)

        used_good = _write_gray_video_u8(good_clip, frames_u8, fps=fps, preferred_codec=clip_codec)
        used_bad = _write_gray_video_u8(bad_clip, bad_frames, fps=fps, preferred_codec=clip_codec)
        clip_codec_used = {"good": used_good, "bad": used_bad}

        # Clip-level GT stores the static per-video degradation fields.
        np.savez_compressed(
            str(gt_clip),
            gain=effective_gain.astype(np.float16),
            mask=soft_mask.astype(np.float16),
            depth=depth.astype(np.float16),
            global_gain=np.array([global_gain], dtype=np.float32),
            band_gains=band_gains.astype(np.float32),
            apex_xy=np.array([apex[0], apex[1]], dtype=np.float32),
        )
        n_clips_written += 1
        n_gt_written += 1

    meta_dir = out_dir / "meta" / split
    _ensure_dir(meta_dir)
    meta = {
        "video": video_path.name,
        "fps": fps,
        "shape": [int(h), int(w)],
        "num_frames": int(t),
        "frame_gap_frames": int(gap_frames),
        "output_mode": output_mode,
        "windows_written": int(n_windows_written),
        "clips_written": int(n_clips_written),
        "degrade_gt_written": int(n_gt_written),
        "severity": severity,
        "tgc_slider_bands": int(TGC_SLIDER_BANDS),
        "global_gain": float(global_gain),
        "band_gains": [float(x) for x in band_gains.tolist()],
        "apex_xy": [float(apex[0]), float(apex[1])],
        "mask_fraction": float(mask.mean()),
        "background_abs_diff_mean": float(np.mean(bg_diffs) if bg_diffs else 0.0),
        "inside_abs_diff_mean": float(np.mean(in_diffs) if in_diffs else 0.0),
    }
    if clip_codec_used is not None:
        meta["clip_codec_requested"] = str(clip_codec)
        meta["clip_codec_used"] = clip_codec_used
        meta["clip_extension"] = str(clip_ext).strip().lower().lstrip(".")
    (meta_dir / f"{vid}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return VideoProcessStats(
        windows_written=n_windows_written,
        clips_written=n_clips_written,
        degrade_gt_written=n_gt_written,
        bg_abs_diff_mean=float(np.mean(bg_diffs) if bg_diffs else 0.0),
        inside_abs_diff_mean=float(np.mean(in_diffs) if in_diffs else 0.0),
        mask_fraction=float(mask.mean()),
        severity=severity,
    )


def _iter_videos(video_dir: Path, extensions: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for ext in extensions:
        files.extend(video_dir.glob(ext))
    return sorted({p.resolve() for p in files if p.is_file()})


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate paired curved-TGC EchoNet windows/clips.")
    ap.add_argument("--video_dir", type=str, default="data/echonet")
    ap.add_argument("--out_dir", type=str, default="data/echonet_derived")
    ap.add_argument(
        "--output_mode",
        choices=("windows", "clips", "both"),
        default="windows",
        help="windows = training windows, clips = full paired videos, both = write both outputs.",
    )
    ap.add_argument("--win", type=int, default=5)
    ap.add_argument(
        "--split_ratio",
        type=float,
        default=0.8,
        help="Train split ratio over selected videos.",
    )
    ap.add_argument(
        "--test_ratio",
        type=float,
        default=0.1,
        help="Test split ratio when --generate_test_split is enabled.",
    )
    ap.add_argument(
        "--generate_test_split",
        dest="generate_test_split",
        action="store_true",
        default=True,
        help="Generate an explicit test split (default: enabled).",
    )
    ap.add_argument(
        "--no_test_split",
        dest="generate_test_split",
        action="store_false",
        help="Disable explicit test split; the non-train remainder becomes val.",
    )
    ap.add_argument("--frame_gap_seconds", type=float, default=0)
    ap.add_argument("--max_windows_per_video", type=int, default=2)
    ap.add_argument("--clip_ext", type=str, default="mp4", help="Clip extension for clips/both mode.")
    ap.add_argument("--clip_codec", type=str, default="mp4v", help="Preferred 4CC codec for clips.")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--extensions", nargs="*", default=["*.avi"])
    ap.add_argument("--max_videos", type=int, default=0, help="0 means all videos.")
    ap.add_argument(
        "--severity_weights",
        nargs=3,
        type=float,
        metavar=("MILD", "MEDIUM", "STRONG"),
        default=[1.0, 2.0, 10.0],
        help="Relative sampling weights for per-video severities",
    )
    args = ap.parse_args()

    video_dir = Path(args.video_dir)
    out_dir = Path(args.out_dir)
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")
    if args.win < 3:
        raise ValueError("--win must be >= 3")
    if not (0.0 < float(args.split_ratio) < 1.0):
        raise ValueError("--split_ratio must be in (0,1)")
    if bool(args.generate_test_split):
        if not (0.0 <= float(args.test_ratio) < 1.0):
            raise ValueError("--test_ratio must be in [0,1) when --generate_test_split is enabled.")
        if float(args.split_ratio) + float(args.test_ratio) >= 1.0:
            raise ValueError("split_ratio + test_ratio must be < 1.0 when generating a test split.")
    clip_ext = str(args.clip_ext).strip().lower().lstrip(".")
    if not clip_ext:
        raise ValueError("--clip_ext must be a non-empty extension.")
    clip_codec = str(args.clip_codec).strip()
    if len(clip_codec) < 4:
        raise ValueError("--clip_codec must be a 4-character codec like mp4v or XVID.")

    videos = _iter_videos(video_dir, args.extensions)
    if not videos:
        raise RuntimeError(f"No videos found under {video_dir} for extensions: {args.extensions}")
    rng = random.Random(int(args.seed))
    rng.shuffle(videos)
    if int(args.max_videos) > 0:
        videos = videos[: int(args.max_videos)]

    n_videos = len(videos)
    generate_test_split = bool(args.generate_test_split)
    if generate_test_split and n_videos < 3:
        print(
            "[WARN] Fewer than 3 videos selected; disabling explicit test split "
            "and using train/val only."
        )
        generate_test_split = False

    if generate_test_split:
        n_train = int(round(n_videos * float(args.split_ratio)))
        n_train = max(1, min(n_train, n_videos - 2))
        n_test = int(round(n_videos * float(args.test_ratio)))
        n_test = max(1, min(n_test, n_videos - n_train - 1))
        n_val = n_videos - n_train - n_test
        if n_val <= 0:
            if n_train >= n_test and n_train > 1:
                n_train -= 1
            elif n_test > 1:
                n_test -= 1
            n_val = n_videos - n_train - n_test
        train_videos = videos[:n_train]
        val_videos = videos[n_train:n_train + n_val]
        test_videos = videos[n_train + n_val:]
    else:
        n_train = int(round(n_videos * float(args.split_ratio)))
        n_train = max(1, min(n_train, n_videos - 1)) if n_videos > 1 else 1
        train_videos = videos[:n_train]
        val_videos = videos[n_train:]
        test_videos = []

    total_windows = 0
    total_clips = 0
    total_degrade_gt = 0
    split_stats = {}
    severity_weights = tuple(float(x) for x in args.severity_weights)
    split_items = [("train", train_videos), ("val", val_videos)]
    if generate_test_split:
        split_items.append(("test", test_videos))
    for split, split_videos in split_items:
        w_counts, c_counts, gt_counts, bg_means, in_means, m_fracs = [], [], [], [], [], []
        severity_counts = {"mild": 0, "medium": 0, "strong": 0}
        severity_schedule = _build_severity_schedule(len(split_videos), severity_weights, rng)
        for vp, severity in tqdm(
            list(zip(split_videos, severity_schedule)), desc=f"{split} videos"
        ):
            try:
                st = _process_video(
                    video_path=vp,
                    split=split,
                    out_dir=out_dir,
                    win=int(args.win),
                    frame_gap_seconds=float(args.frame_gap_seconds),
                    max_windows_per_video=int(args.max_windows_per_video),
                    output_mode=str(args.output_mode),
                    clip_ext=clip_ext,
                    clip_codec=clip_codec,
                    severity=severity,
                    rng=rng,
                )
            except Exception as ex:
                print(f"[WARN] Skipping {vp.name}: {ex}")
                continue
            w_counts.append(st.windows_written)
            c_counts.append(st.clips_written)
            gt_counts.append(st.degrade_gt_written)
            bg_means.append(st.bg_abs_diff_mean)
            in_means.append(st.inside_abs_diff_mean)
            m_fracs.append(st.mask_fraction)
            severity_counts[st.severity] = severity_counts.get(st.severity, 0) + 1
            total_windows += st.windows_written
            total_clips += st.clips_written
            total_degrade_gt += st.degrade_gt_written
        split_windows_total = int(np.sum(w_counts) if w_counts else 0)
        split_clips_total = int(np.sum(c_counts) if c_counts else 0)
        split_samples_total = split_windows_total + split_clips_total
        split_gt_total = int(np.sum(gt_counts) if gt_counts else 0)
        split_stats[split] = {
            "videos_processed": int(len(w_counts)),
            "windows_total": split_windows_total,
            "clips_total": split_clips_total,
            "samples_total": split_samples_total,
            "degrade_gt_total": split_gt_total,
            "degrade_gt_ratio": float(split_gt_total / max(1, split_samples_total)),
            "windows_mean": float(np.mean(w_counts) if w_counts else 0.0),
            "clips_mean": float(np.mean(c_counts) if c_counts else 0.0),
            "bg_abs_diff_mean": float(np.mean(bg_means) if bg_means else 0.0),
            "inside_abs_diff_mean": float(np.mean(in_means) if in_means else 0.0),
            "mask_fraction_mean": float(np.mean(m_fracs) if m_fracs else 0.0),
            "severity_counts": severity_counts,
        }

    summary = {
        "video_dir": str(video_dir),
        "out_dir": str(out_dir),
        "num_videos_selected": int(len(videos)),
        "split_ratio": float(args.split_ratio),
        "generate_test_split": bool(generate_test_split),
        "test_ratio": float(args.test_ratio if generate_test_split else 0.0),
        "split_counts": {
            "train": int(len(train_videos)),
            "val": int(len(val_videos)),
            "test": int(len(test_videos)),
        },
        "output_mode": str(args.output_mode),
        "win": int(args.win),
        "frame_gap_seconds": float(args.frame_gap_seconds),
        "max_windows_per_video": int(args.max_windows_per_video),
        "clip_ext": clip_ext,
        "clip_codec": clip_codec,
        "seed": int(args.seed),
        "severity_weights": {
            "mild": float(severity_weights[0]),
            "medium": float(severity_weights[1]),
            "strong": float(severity_weights[2]),
        },
        "total_windows": int(total_windows),
        "total_clips": int(total_clips),
        "total_samples": int(total_windows + total_clips),
        "total_degrade_gt": int(total_degrade_gt),
        "degrade_gt_ratio": float(total_degrade_gt / max(1, (total_windows + total_clips))),
        "split_stats": split_stats,
    }
    _ensure_dir(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EchoNet paired generation summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
