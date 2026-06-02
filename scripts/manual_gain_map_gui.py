#!/usr/bin/env python3
"""
Manual GUI editor to create EchoNet-compatible gain maps for real paired data.

Modes:
  1) Raw videos mode:
     <dataset_root>/scene_###/{good,bad}/*.mp4...
     Saves one gain map per bad video under:
       <dataset_root>/gain_maps/<scene>/<bad_video_stem>.npz
  2) Derived frames mode (legacy):
     <data_root>/frames/<split>/{good,bad}/...

Writes:
  - full-video GT map:
      raw-videos mode: <dataset_root>/gain_maps/<scene>/<bad_video_stem>.npz
      frames mode:     <data_root>/frames/<split>/degrade_gt/<rel_video>.npz
  - per-window GT maps (for training compatibility):
      <data_root>/windows/<split>/degrade_gt/<rel_video>/seq_xxxxx/center.npz

Each NPZ stores:
  - gain  : 2D gain map (float16/float32)
  - delta : bad_center - good_center
  - mask  : soft foreground mask in [0, 1]

UI (5 views in a 3x2 canvas):
  [Bad Input] [Gain Map] [Depth-vs-Gain Plot]
  [Bad*Gain ] [Good Input] [empty]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

DEFAULT_KOLLMANN_ALIGNED_EXPORT = os.path.join(
    "data",
    "Kollmann_05_02_26_cropped",
    "aligned_export",
)


def _odd_kernel(k: int, fallback: int = 1) -> int:
    try:
        v = int(k)
    except Exception:
        v = int(fallback)
    if v <= 0:
        v = int(fallback)
    if v % 2 == 0:
        v += 1
    return max(1, v)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_gray_float(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img.astype(np.float32) / 255.0


def _load_center_frame(seq_dir: str) -> Tuple[np.ndarray, str]:
    paths = sorted(glob.glob(os.path.join(seq_dir, "*.png")))
    if not paths:
        raise RuntimeError(f"No PNG frames found in sequence: {seq_dir}")
    center_idx = len(paths) // 2
    center_path = paths[center_idx]
    return _read_gray_float(center_path), center_path


def _collect_seqs_like_dataset(scene_dir: str) -> Dict[str, str]:
    """
    Mirrors datasets/video_pairs.py sequence discovery:
    - scene/seq_*
    - scene/*/seq_*
    """
    seq_map: Dict[str, str] = {}
    if not os.path.isdir(scene_dir):
        return seq_map

    for d in sorted(glob.glob(os.path.join(scene_dir, "seq_*"))):
        if os.path.isdir(d):
            seq_map[os.path.basename(d)] = d

    for sub in sorted(glob.glob(os.path.join(scene_dir, "*"))):
        if not os.path.isdir(sub):
            continue
        for d in sorted(glob.glob(os.path.join(sub, "seq_*"))):
            if os.path.isdir(d):
                seq_map.setdefault(os.path.basename(d), d)
    return seq_map


@dataclass
class SeqPair:
    rel_good_seq: str
    good_seq_dir: str
    bad_seq_dir: str
    gt_path: str


@dataclass
class VideoGroup:
    key: str
    rel_video: str
    good_frames_dir: str
    bad_frames_dir: str
    frame_pairs: List[Tuple[str, str]]
    window_sequences: List[SeqPair]
    frame_gt_path: str
    good_video_path: Optional[str] = None
    bad_video_path: Optional[str] = None
    good_rel: Optional[str] = None
    bad_rel: Optional[str] = None


def _collect_frame_video_dirs(base_dir: str) -> Dict[str, str]:
    """
    Collect directories that directly contain PNG frames.
    Returns map {relative_video_path: absolute_dir}.
    """
    out: Dict[str, str] = {}
    if not os.path.isdir(base_dir):
        return out

    for root, _dirs, files in os.walk(base_dir):
        has_png = any(f.lower().endswith(".png") for f in files)
        if not has_png:
            continue
        rel = os.path.normpath(os.path.relpath(root, base_dir))
        out[rel] = root
    return out


def collect_window_pairs_for_video(data_root: str, split: str, rel_video: str) -> List[SeqPair]:
    good_video_win_dir = os.path.join(data_root, "windows", split, "good", rel_video)
    bad_video_win_dir = os.path.join(data_root, "windows", split, "bad", rel_video)
    if not (os.path.isdir(good_video_win_dir) and os.path.isdir(bad_video_win_dir)):
        return []

    good_seqs = _collect_seqs_like_dataset(good_video_win_dir)
    bad_seqs = _collect_seqs_like_dataset(bad_video_win_dir)
    out: List[SeqPair] = []
    for name, gpath in sorted(good_seqs.items()):
        bpath = bad_seqs.get(name)
        if bpath is None:
            continue
        rel_good_seq = os.path.normpath(os.path.join(rel_video, name))
        gt_path = os.path.join(data_root, "windows", split, "degrade_gt", rel_good_seq, "center.npz")
        out.append(
            SeqPair(
                rel_good_seq=rel_good_seq,
                good_seq_dir=gpath,
                bad_seq_dir=bpath,
                gt_path=gt_path,
            )
        )
    return out


def collect_video_groups(data_root: str, split: str) -> List[VideoGroup]:
    good_base = os.path.join(data_root, "frames", split, "good")
    bad_base = os.path.join(data_root, "frames", split, "bad")
    if not (os.path.isdir(good_base) and os.path.isdir(bad_base)):
        raise RuntimeError(
            f"Expected paired frame folders were not found:\n"
            f"  good: {good_base}\n"
            f"  bad : {bad_base}"
        )

    good_videos = _collect_frame_video_dirs(good_base)
    bad_videos = _collect_frame_video_dirs(bad_base)
    shared = sorted(set(good_videos.keys()) & set(bad_videos.keys()))
    if not shared:
        raise RuntimeError(f"No paired full-video frame folders found under {os.path.join(data_root, 'frames', split)}")

    groups: List[VideoGroup] = []
    for rel_video in shared:
        good_dir = good_videos[rel_video]
        bad_dir = bad_videos[rel_video]
        good_frames = sorted(glob.glob(os.path.join(good_dir, "*.png")))
        bad_frames = sorted(glob.glob(os.path.join(bad_dir, "*.png")))
        n = min(len(good_frames), len(bad_frames))
        if n <= 0:
            continue

        frame_pairs = list(zip(good_frames[:n], bad_frames[:n]))
        window_sequences = collect_window_pairs_for_video(data_root, split, rel_video)
        frame_gt_path = os.path.join(data_root, "frames", split, "degrade_gt", f"{rel_video}.npz")

        groups.append(
            VideoGroup(
                key=rel_video.replace("\\", "/"),
                rel_video=rel_video,
                good_frames_dir=good_dir,
                bad_frames_dir=bad_dir,
                frame_pairs=frame_pairs,
                window_sequences=window_sequences,
                frame_gt_path=frame_gt_path,
            )
        )

    if not groups:
        raise RuntimeError("No valid paired full-video groups with PNG frames were found.")
    return groups


def _collect_videos_in_dir(folder: str, extensions: List[str]) -> List[str]:
    vids: List[str] = []
    for ext in extensions:
        vids.extend(glob.glob(os.path.join(folder, ext)))
    out: List[str] = []
    seen = set()
    for p in sorted(vids):
        ap = os.path.abspath(p)
        if ap in seen:
            continue
        seen.add(ap)
        out.append(ap)
    return out


def _pair_scene_good_bad(scene: str, good_videos: List[str], bad_videos: List[str]) -> List[Tuple[str, str, str]]:
    """
    Returns list of (pair_id, good_video_path, bad_video_path).
    - exact basename matches first
    - remaining bad videos use the first good as anchor
    """
    out: List[Tuple[str, str, str]] = []
    if not good_videos or not bad_videos:
        return out

    good_by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in good_videos}
    bad_by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in bad_videos}

    used_bad = set()
    shared = sorted(set(good_by_stem.keys()) & set(bad_by_stem.keys()))
    for stem in shared:
        g = good_by_stem[stem]
        b = bad_by_stem[stem]
        pair_id = f"{scene}__{os.path.splitext(os.path.basename(b))[0]}"
        out.append((pair_id, g, b))
        used_bad.add(b)

    anchor_good = sorted(good_videos)[0]
    for b in sorted(bad_videos):
        if b in used_bad:
            continue
        pair_id = f"{scene}__{os.path.splitext(os.path.basename(b))[0]}"
        out.append((pair_id, anchor_good, b))
    return out


def collect_video_groups_from_dataset_videos(
    dataset_root: str,
    gain_maps_root: str,
    frame_cache_root: str,
    extensions: List[str],
) -> List[VideoGroup]:
    groups: List[VideoGroup] = []
    scene_dirs = [
        d for d in sorted(os.listdir(dataset_root))
        if os.path.isdir(os.path.join(dataset_root, d)) and d.lower().startswith("scene_")
    ]
    if not scene_dirs:
        raise RuntimeError(
            f"No scene directories found under dataset root: {dataset_root}"
        )

    for scene in scene_dirs:
        good_dir = os.path.join(dataset_root, scene, "good")
        bad_dir = os.path.join(dataset_root, scene, "bad")
        if not (os.path.isdir(good_dir) and os.path.isdir(bad_dir)):
            continue

        good_videos = _collect_videos_in_dir(good_dir, extensions)
        bad_videos = _collect_videos_in_dir(bad_dir, extensions)
        if not good_videos or not bad_videos:
            continue

        for pair_id, good_path, bad_path in _pair_scene_good_bad(scene, good_videos, bad_videos):
            scene_cache_dir = os.path.join(frame_cache_root, scene, os.path.splitext(os.path.basename(bad_path))[0])
            good_cache_dir = os.path.join(scene_cache_dir, "good")
            bad_cache_dir = os.path.join(scene_cache_dir, "bad")
            frame_gt_path = os.path.join(
                gain_maps_root,
                scene,
                f"{os.path.splitext(os.path.basename(bad_path))[0]}.npz",
            )
            groups.append(
                VideoGroup(
                    key=pair_id.replace("\\", "/"),
                    rel_video=pair_id.replace("\\", "/"),
                    good_frames_dir=good_cache_dir,
                    bad_frames_dir=bad_cache_dir,
                    frame_pairs=[],
                    window_sequences=[],
                    frame_gt_path=frame_gt_path,
                    good_video_path=good_path,
                    bad_video_path=bad_path,
                    good_rel=os.path.relpath(good_path, dataset_root),
                    bad_rel=os.path.relpath(bad_path, dataset_root),
                )
            )

    if not groups:
        raise RuntimeError(
            f"No usable good/bad video pairs found under dataset root: {dataset_root}"
        )
    return groups


def build_mask(
    bad: np.ndarray,
    good: np.ndarray,
    mode: str,
    threshold: float,
    close_kernel: int,
    blur_kernel: int,
) -> np.ndarray:
    if mode == "ones":
        return np.ones_like(bad, dtype=np.float32)

    m = ((bad > threshold) | (good > threshold)).astype(np.uint8) * 255
    ck = _odd_kernel(close_kernel, fallback=3)
    if ck > 1:
        ker = np.ones((ck, ck), dtype=np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=1)
    bk = _odd_kernel(blur_kernel, fallback=9)
    if bk > 1:
        m = cv2.GaussianBlur(m, (bk, bk), 0)
    out = (m.astype(np.float32) / 255.0).clip(0.0, 1.0)
    if float(out.max()) < 1e-5:
        out[:] = 1.0
    return out


def init_correction_gain(
    mode: str,
    bad: np.ndarray,
    good: np.ndarray,
    mask: np.ndarray,
    gain_min: float,
    gain_max: float,
    ratio_blur_kernel: int,
) -> np.ndarray:
    if mode == "ones":
        g = np.ones_like(bad, dtype=np.float32)
    else:
        g = good / np.clip(bad, 1e-4, None)
        g = np.clip(g, gain_min, gain_max)
        k = _odd_kernel(ratio_blur_kernel, fallback=21)
        if k > 1:
            g = cv2.GaussianBlur(g, (k, k), 0)
    g = g * mask + (1.0 - mask) * 1.0
    return np.clip(g.astype(np.float32), gain_min, gain_max)


def correction_to_saved_gain(correction_gain: np.ndarray, direction: str) -> np.ndarray:
    if direction == "degradation":
        return 1.0 / np.clip(correction_gain, 1e-4, None)
    return correction_gain


def saved_gain_to_correction(saved_gain: np.ndarray, direction: str) -> np.ndarray:
    if direction == "degradation":
        return 1.0 / np.clip(saved_gain, 1e-4, None)
    return saved_gain


def _gray_to_bgr_u8(x01: np.ndarray) -> np.ndarray:
    u8 = (np.clip(x01, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


class GainMapEditor:
    def __init__(self, args: argparse.Namespace, groups: List[VideoGroup]) -> None:
        self.args = args
        self.groups = groups
        self.group_idx = int(min(max(0, args.start_index), max(0, len(groups) - 1)))
        self.frame_preview_idx = 0

        self.bad: Optional[np.ndarray] = None
        self.good: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self.gain: Optional[np.ndarray] = None
        self.gain_init: Optional[np.ndarray] = None
        self.loaded_from_gt_path: Optional[str] = None

        self.video_frame_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.window_center_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.brush_cache: Dict[int, np.ndarray] = {}
        self.undo_stack: List[np.ndarray] = []

        self.brush_radius = int(max(1, args.brush_radius))
        self.brush_strength = float(max(1e-4, args.brush_strength))
        self.brush_mode = str(args.brush_mode).strip().lower()
        if self.brush_mode not in ("round", "horizontal"):
            self.brush_mode = "round"
        self.max_undo = int(max(1, args.max_undo))
        self.dirty = False
        self.show_help = True
        self.show_mask_outline = bool(args.show_mask_outline)
        self.use_mask = bool(args.use_mask)
        self.quit_armed = False
        self.status_msg = ""

        self.dragging = False
        self.graph_dragging = False
        self.overall_gain_dragging = False
        self.drag_sign = 1.0
        self.mouse_local_xy: Optional[Tuple[int, int]] = None

        self.display_scale = 1.0
        self.grid_w = 0
        self.grid_h = 0
        self.canvas_w = 0
        self.canvas_h = 0
        self.panel_rects: Dict[str, Tuple[int, int, int, int]] = {}
        self.overall_gain_slider_rect: Optional[Tuple[int, int, int, int]] = None

        self.dtype_np = np.float16 if args.dtype == "float16" else np.float32
        self.slider_max = 1000
        self.global_gain = self._clip_gain_scalar(1.0)
        self._unity_mask_cache: Optional[np.ndarray] = None

        self.window_name = args.window_name
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._on_mouse)
        self._load_group(self.group_idx)

    @property
    def current_group(self) -> VideoGroup:
        return self.groups[self.group_idx]

    def _set_status(self, msg: str) -> None:
        self.status_msg = msg

    def _clear_transient(self) -> None:
        self.quit_armed = False

    def _normalize_good_bad_pair(
        self,
        good: np.ndarray,
        bad: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Keep pair loading consistent across full-frame preview and window centers:
        - good is resized to bad resolution if needed
        - both maps are float32 in [0, 1]
        """
        if good.shape != bad.shape:
            good = cv2.resize(good, (bad.shape[1], bad.shape[0]), interpolation=cv2.INTER_LINEAR)
        good = np.clip(good.astype(np.float32), 0.0, 1.0)
        bad = np.clip(bad.astype(np.float32), 0.0, 1.0)
        return bad, good

    def _resize_2d_to_hw(self, arr: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
        """Resize 2D arrays to (h, w) using linear interpolation, preserving dtype=float32."""
        target_h, target_w = target_hw
        out = np.asarray(arr, dtype=np.float32)
        if out.shape != (target_h, target_w):
            out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return out.astype(np.float32)

    def _get_brush_kernel(self, radius: int) -> np.ndarray:
        radius = int(max(1, radius))
        if radius in self.brush_cache:
            return self.brush_cache[radius]
        d = np.arange(-radius, radius + 1, dtype=np.float32)
        xx, yy = np.meshgrid(d, d)
        dist = np.sqrt(xx * xx + yy * yy)
        ker = np.clip(1.0 - dist / float(radius + 1e-6), 0.0, 1.0).astype(np.float32)
        self.brush_cache[radius] = ker
        return ker

    def _clip_gain_scalar(self, v: float) -> float:
        return float(min(max(float(v), float(self.args.gain_min)), float(self.args.gain_max)))

    def _gain_to_slider(self, gain_value: float) -> int:
        gmin = float(self.args.gain_min)
        gmax = float(self.args.gain_max)
        if gmax <= gmin + 1e-9:
            return 0
        frac = (float(gain_value) - gmin) / (gmax - gmin)
        frac = float(min(max(frac, 0.0), 1.0))
        return int(round(frac * self.slider_max))

    def _slider_to_gain(self, slider_value: int) -> float:
        gmin = float(self.args.gain_min)
        gmax = float(self.args.gain_max)
        if gmax <= gmin + 1e-9:
            return gmin
        frac = float(min(max(int(slider_value), 0), self.slider_max)) / float(self.slider_max)
        return self._clip_gain_scalar(gmin + frac * (gmax - gmin))

    def _on_overall_gain_slider(self, slider_value: int) -> None:
        new_gain = self._slider_to_gain(slider_value)
        if abs(new_gain - self.global_gain) <= 1e-6:
            return
        self.global_gain = new_gain
        self.dirty = True
        self._set_status(f"Overall gain knob: {self.global_gain:.3f}")

    def _set_mask_outline(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.show_mask_outline:
            return
        self.show_mask_outline = enabled
        self._set_status(f"Mask outline: {'ON' if self.show_mask_outline else 'OFF'}")

    def _set_use_mask(self, enabled: bool, *, mark_dirty: bool = True) -> None:
        enabled = bool(enabled)
        if enabled == self.use_mask:
            return
        self.use_mask = enabled
        self._enforce_mask_and_bounds()
        if mark_dirty:
            self.dirty = True
        self._set_status(f"Mask usage: {'ON' if self.use_mask else 'OFF'}")

    def _adjust_brush_radius(self, delta: int) -> None:
        self.brush_radius = int(min(512, max(1, self.brush_radius + int(delta))))
        self._set_status(f"Brush radius: {self.brush_radius}")

    def _adjust_brush_strength(self, scale: float) -> None:
        self.brush_strength = float(min(1.0, max(1e-4, self.brush_strength * float(scale))))
        self._set_status(f"Brush strength: {self.brush_strength:.4f}")

    def _active_mask(self) -> np.ndarray:
        assert self.mask is not None
        if self.use_mask:
            return self.mask
        if self._unity_mask_cache is None or self._unity_mask_cache.shape != self.mask.shape:
            self._unity_mask_cache = np.ones_like(self.mask, dtype=np.float32)
        return self._unity_mask_cache

    def _extract_video_to_gray_pngs(self, video_path: str, out_dir: str) -> Tuple[List[str], float]:
        _ensure_dir(out_dir)
        # Preview extraction is cached on disk so revisiting a video group stays fast.
        existing = sorted(glob.glob(os.path.join(out_dir, "f*.png")))
        if existing:
            return existing, float(self.args.preview_fps)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = float(self.args.preview_fps)

        idx = 0
        kept = 0
        stride = int(max(1, self.args.preview_frame_stride))
        max_frames = int(max(0, self.args.preview_max_frames))
        out_paths: List[str] = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride != 0:
                idx += 1
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            out_path = os.path.join(out_dir, f"f{kept:05d}.png")
            if not cv2.imwrite(out_path, gray):
                cap.release()
                raise RuntimeError(f"Failed to write cached preview frame: {out_path}")
            out_paths.append(out_path)
            kept += 1
            idx += 1

            if max_frames > 0 and kept >= max_frames:
                break

        cap.release()
        return out_paths, fps

    def _materialize_current_group_frames(self) -> None:
        group = self.current_group
        if group.frame_pairs:
            return
        if not group.good_video_path or not group.bad_video_path:
            return

        good_paths, _ = self._extract_video_to_gray_pngs(group.good_video_path, group.good_frames_dir)
        bad_paths, _ = self._extract_video_to_gray_pngs(group.bad_video_path, group.bad_frames_dir)
        n = min(len(good_paths), len(bad_paths))
        if n <= 0:
            raise RuntimeError(
                f"No usable frames after preview extraction for pair:\n"
                f"  good={group.good_video_path}\n"
                f"  bad ={group.bad_video_path}"
            )
        group.frame_pairs = list(zip(good_paths[:n], bad_paths[:n]))

    def _load_preview_frame(self, frame_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        n = len(self.current_group.frame_pairs)
        frame_idx = int(min(max(0, frame_idx), max(0, n - 1)))
        cached = self.video_frame_cache.get(frame_idx)
        if cached is not None:
            return cached

        good_path, bad_path = self.current_group.frame_pairs[frame_idx]
        good = _read_gray_float(good_path)
        bad = _read_gray_float(bad_path)
        bad, good = self._normalize_good_bad_pair(good=good, bad=bad)

        self.video_frame_cache[frame_idx] = (bad, good)
        return bad, good

    def _load_window_center_frames(self, seq: SeqPair) -> Tuple[np.ndarray, np.ndarray]:
        key = seq.rel_good_seq.replace("\\", "/")
        cached = self.window_center_cache.get(key)
        if cached is not None:
            return cached

        good, _ = _load_center_frame(seq.good_seq_dir)
        bad, _ = _load_center_frame(seq.bad_seq_dir)
        bad, good = self._normalize_good_bad_pair(good=good, bad=bad)
        self.window_center_cache[key] = (bad, good)
        return bad, good

    def _load_existing_for_group(self, target_hw: Tuple[int, int]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
        existing_direction = self.args.existing_direction or self.args.save_direction
        target_h, target_w = target_hw
        candidate_paths: List[str] = []
        # Prefer full-video map first, then fall back to any linked window center map.
        if os.path.isfile(self.current_group.frame_gt_path):
            candidate_paths.append(self.current_group.frame_gt_path)
        candidate_paths.extend(
            [seq.gt_path for seq in self.current_group.window_sequences if os.path.isfile(seq.gt_path)]
        )

        for gt_path in candidate_paths:
            try:
                with np.load(gt_path) as data:
                    if "gain" not in data:
                        continue
                    g = np.asarray(data["gain"], dtype=np.float32)
                    m = np.asarray(data["mask"], dtype=np.float32) if "mask" in data else None
            except Exception:
                continue

            g = np.squeeze(g)
            if g.ndim != 2:
                continue
            g = self._resize_2d_to_hw(g, target_hw=(target_h, target_w))
            corr = saved_gain_to_correction(g, existing_direction)
            corr = np.clip(corr, self.args.gain_min, self.args.gain_max).astype(np.float32)

            mask = None
            if m is not None:
                m = np.squeeze(m)
                if m.ndim == 2:
                    mask = self._resize_2d_to_hw(m, target_hw=(target_h, target_w))
                    mask = np.clip(mask, 0.0, 1.0)

            return corr, mask, gt_path
        return None, None, None

    def _load_group(self, idx: int) -> None:
        self.group_idx = int(min(max(0, idx), len(self.groups) - 1))
        self.video_frame_cache = {}
        self.window_center_cache = {}
        self.undo_stack = []
        self._materialize_current_group_frames()
        self.frame_preview_idx = len(self.current_group.frame_pairs) // 2
        self.loaded_from_gt_path = None
        self.global_gain = self._clip_gain_scalar(1.0)

        self.bad, self.good = self._load_preview_frame(self.frame_preview_idx)
        h, w = self.bad.shape

        existing_corr, existing_mask, loaded_path = self._load_existing_for_group((h, w))
        self.loaded_from_gt_path = None

        if existing_mask is None:
            self.mask = build_mask(
                bad=self.bad,
                good=self.good,
                mode=self.args.mask_mode,
                threshold=self.args.mask_threshold,
                close_kernel=self.args.mask_close_kernel,
                blur_kernel=self.args.mask_blur_kernel,
            )
        else:
            self.mask = existing_mask

        if existing_corr is not None and self.args.prefer_existing:
            self.gain = existing_corr
            self.loaded_from_gt_path = loaded_path
        else:
            self.gain = init_correction_gain(
                mode=self.args.init_mode,
                bad=self.bad,
                good=self.good,
                mask=self._active_mask(),
                gain_min=self.args.gain_min,
                gain_max=self.args.gain_max,
                ratio_blur_kernel=self.args.ratio_blur_kernel,
            )

        self._enforce_mask_and_bounds()
        self.gain_init = self.gain.copy()
        self.dirty = False

        n_win = len(self.current_group.window_sequences)
        missing = sum(1 for s in self.current_group.window_sequences if not os.path.isfile(s.gt_path))
        if n_win == 0:
            missing = 0
        self._set_status(
            f"Loaded video {self.group_idx + 1}/{len(self.groups)} "
            f"({len(self.current_group.frame_pairs)} frames, {n_win} windows, missing GT: {missing})"
        )

    def _enforce_mask_and_bounds(self) -> None:
        if self.gain is None or self.mask is None:
            return
        active_mask = self._active_mask()
        self.gain = np.clip(self.gain, self.args.gain_min, self.args.gain_max)
        self.gain = self.gain * active_mask + (1.0 - active_mask) * 1.0
        self.gain = np.clip(self.gain, self.args.gain_min, self.args.gain_max).astype(np.float32)

    def _effective_gain_map(self) -> np.ndarray:
        assert self.gain is not None
        g = np.clip(self.gain * float(self.global_gain), self.args.gain_min, self.args.gain_max).astype(np.float32)
        if self.mask is not None:
            active_mask = self._active_mask()
            g = g * active_mask + (1.0 - active_mask) * 1.0
        return np.clip(g, self.args.gain_min, self.args.gain_max).astype(np.float32)

    def _gain_to_gray_vis(self, gain_map: np.ndarray) -> np.ndarray:
        """
        Render gain as grayscale with neutral effect (gain=1.0) at mid-gray.
        Brighter = gain>1, darker = gain<1.
        """
        g = gain_map.astype(np.float32)
        up_span = max(float(self.args.gain_max) - 1.0, 1e-6)
        down_span = max(1.0 - float(self.args.gain_min), 1e-6)
        norm = np.where(
            g >= 1.0,
            0.5 + 0.5 * ((g - 1.0) / up_span),
            0.5 - 0.5 * ((1.0 - g) / down_span),
        )
        u8 = (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    def _profile_plot_rect(self, h: int, w: int) -> Tuple[int, int, int, int]:
        x0, y0 = 56, 36
        x1 = max(x0 + 1, w - 18)
        y1 = max(y0 + 1, h - 36)
        x1 = min(x1, max(x0 + 1, w - 2))
        y1 = min(y1, max(y0 + 1, h - 2))
        return x0, y0, x1, y1

    def _compute_depth_profiles(
        self,
        bad: np.ndarray,
        good: np.ndarray,
        gain: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        blend_edit = gain * mask + (1.0 - mask) * 1.0
        ref_gain = np.clip(good / np.clip(bad, 1e-4, None), self.args.gain_min, self.args.gain_max)
        blend_ref = ref_gain * mask + (1.0 - mask) * 1.0
        prof_edit = np.mean(blend_edit, axis=1)
        prof_ref = np.mean(blend_ref, axis=1)
        k = 9
        prof_edit = cv2.GaussianBlur(prof_edit.reshape(-1, 1), (1, k), 0).reshape(-1)
        prof_ref = cv2.GaussianBlur(prof_ref.reshape(-1, 1), (1, k), 0).reshape(-1)
        return prof_edit.astype(np.float32), prof_ref.astype(np.float32)

    def _apply_profile_drag(self, local_x: int, local_y: int) -> None:
        if self.bad is None or self.good is None or self.gain is None or self.mask is None:
            return
        active_mask = self._active_mask()
        h, w = self.gain.shape
        x0, y0, x1, y1 = self._profile_plot_rect(h, w)
        if x1 <= x0 or y1 <= y0:
            return

        cx = int(min(max(local_x, x0), x1))
        cy = int(min(max(local_y, y0), y1))
        depth = float(cx - x0) / float(max(1, x1 - x0))
        row = int(round(depth * float(h - 1)))
        row = int(min(max(row, 0), h - 1))

        span = max(float(self.args.gain_max) - float(self.args.gain_min), 1e-6)
        frac_up = 1.0 - float(cy - y0) / float(max(1, y1 - y0))
        target_eff = float(self.args.gain_min) + np.clip(frac_up, 0.0, 1.0) * span

        current_eff = self._effective_gain_map()
        prof_edit, _prof_ref = self._compute_depth_profiles(self.bad, self.good, current_eff, active_mask)
        current_row_gain = float(prof_edit[row])

        delta_eff = target_eff - current_row_gain
        if abs(delta_eff) < 1e-4:
            return
        delta_base = delta_eff / max(float(self.global_gain), 1e-6)

        r = int(max(1, self.brush_radius))
        yb0 = max(0, row - r)
        yb1 = min(h, row + r + 1)
        rows = np.arange(yb0, yb1, dtype=np.float32)
        band = np.clip(1.0 - np.abs(rows - float(row)) / float(r + 1e-6), 0.0, 1.0).reshape(-1, 1)
        patch_m = active_mask[yb0:yb1, :]
        self.gain[yb0:yb1, :] = self.gain[yb0:yb1, :] + float(delta_base) * band * patch_m
        self._enforce_mask_and_bounds()
        self.dirty = True
        self._set_status(
            f"Graph edit depth={depth:.3f} row={row} target={target_eff:.3f} "
            f"current={current_row_gain:.3f}"
        )

    def _render_gain_profile_panel(
        self,
        bad: np.ndarray,
        good: np.ndarray,
        gain: np.ndarray,
        mask: np.ndarray,
        h: int,
        w: int,
    ) -> np.ndarray:
        """
        Fifth panel: normalized depth (x) vs gain (y), similar to training plots.
        Shows:
          - edited gain profile
          - reference profile from good/bad ratio
        """
        panel = np.full((h, w, 3), 20, dtype=np.uint8)
        x0, y0, x1, y1 = self._profile_plot_rect(h, w)
        cv2.rectangle(panel, (x0, y0), (x1, y1), (48, 48, 48), 1, cv2.LINE_AA)

        prof_edit, prof_ref = self._compute_depth_profiles(bad, good, gain, mask)

        gmin = float(self.args.gain_min)
        gmax = float(self.args.gain_max)
        span = max(gmax - gmin, 1e-6)

        # Grid lines
        for i in range(5):
            t = i / 4.0
            xx = int(round(x0 + t * (x1 - x0)))
            yy = int(round(y0 + t * (y1 - y0)))
            cv2.line(panel, (xx, y0), (xx, y1), (34, 34, 34), 1, cv2.LINE_AA)
            cv2.line(panel, (x0, yy), (x1, yy), (34, 34, 34), 1, cv2.LINE_AA)

        # Neutral (gain=1.0) guide if in range
        if gmin <= 1.0 <= gmax:
            yn = int(round(y1 - ((1.0 - gmin) / span) * (y1 - y0)))
            cv2.line(panel, (x0, yn), (x1, yn), (85, 85, 85), 1, cv2.LINE_AA)

        depth = np.linspace(0.0, 1.0, num=len(prof_edit), dtype=np.float32)

        def _to_pts(profile: np.ndarray) -> np.ndarray:
            px = x0 + depth * float(x1 - x0)
            py = y1 - ((profile.astype(np.float32) - gmin) / span) * float(y1 - y0)
            pts = np.stack([px, py], axis=1)
            pts[:, 0] = np.clip(pts[:, 0], x0, x1)
            pts[:, 1] = np.clip(pts[:, 1], y0, y1)
            return np.round(pts).astype(np.int32)

        pts_ref = _to_pts(prof_ref)
        pts_edit = _to_pts(prof_edit)
        cv2.polylines(panel, [pts_ref], False, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.polylines(panel, [pts_edit], False, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(panel, "x: normalized depth", (x0, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(panel, f"y: gain [{gmin:.2f},{gmax:.2f}]", (x0 + 160, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.line(panel, (x1 - 185, y0 + 10), (x1 - 160, y0 + 10), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, "Edited", (x1 - 152, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.line(panel, (x1 - 185, y0 + 26), (x1 - 160, y0 + 26), (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, "Good/Bad ref", (x1 - 152, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

        return panel

    def _set_preview_frame(self, idx: int) -> None:
        n = len(self.current_group.frame_pairs)
        idx = int(min(max(0, idx), n - 1))
        self.frame_preview_idx = idx
        bad, good = self._load_preview_frame(self.frame_preview_idx)
        self.bad, self.good = bad, good
        if self.gain is None or self.mask is None:
            return
        target_hw = self.bad.shape
        self.gain = self._resize_2d_to_hw(self.gain, target_hw)
        if self.gain_init is not None:
            self.gain_init = self._resize_2d_to_hw(self.gain_init, target_hw)
        self.mask = np.clip(self._resize_2d_to_hw(self.mask, target_hw), 0.0, 1.0)
        self._enforce_mask_and_bounds()
        self._set_status(f"Preview frame {self.frame_preview_idx + 1}/{n}")

    def _push_undo(self) -> None:
        if self.gain is None:
            return
        self.undo_stack.append(self.gain.copy())
        if len(self.undo_stack) > self.max_undo:
            self.undo_stack.pop(0)

    def _undo(self) -> None:
        if not self.undo_stack:
            self._set_status("Undo stack is empty.")
            return
        self.gain = self.undo_stack.pop()
        self._enforce_mask_and_bounds()
        self.dirty = True
        self._set_status("Undo.")

    def _paint(self, x: int, y: int, sign: float) -> None:
        if self.gain is None or self.mask is None:
            return
        active_mask = self._active_mask()
        h, w = self.gain.shape
        if x < 0 or y < 0 or x >= w or y >= h:
            return

        r = int(max(1, self.brush_radius))
        delta = float(sign) * float(self.brush_strength)
        if self.brush_mode == "horizontal":
            y0 = max(0, y - r)
            y1 = min(h, y + r + 1)
            rows = np.arange(y0, y1, dtype=np.float32)
            prof = np.clip(1.0 - np.abs(rows - float(y)) / float(r + 1e-6), 0.0, 1.0).reshape(-1, 1)
            patch_m = active_mask[y0:y1, :]
            self.gain[y0:y1, :] = self.gain[y0:y1, :] + delta * prof * patch_m
        else:
            ker = self._get_brush_kernel(r)
            x0 = max(0, x - r)
            y0 = max(0, y - r)
            x1 = min(w, x + r + 1)
            y1 = min(h, y + r + 1)

            kx0 = x0 - (x - r)
            ky0 = y0 - (y - r)
            kx1 = kx0 + (x1 - x0)
            ky1 = ky0 + (y1 - y0)
            patch_k = ker[ky0:ky1, kx0:kx1]
            patch_m = active_mask[y0:y1, x0:x1]
            self.gain[y0:y1, x0:x1] = self.gain[y0:y1, x0:x1] + delta * patch_k * patch_m
        self._enforce_mask_and_bounds()
        self.dirty = True

    def _canvas_xy_to_panel_xy(self, x: int, y: int) -> Optional[Tuple[str, int, int]]:
        if self.bad is None or not self.panel_rects:
            return None
        canvas_xy = self._window_xy_to_canvas_xy(x, y)
        if canvas_xy is None:
            return None
        fx, fy = canvas_xy
        if fx >= self.grid_w or fy >= self.grid_h:
            return None
        for name in ("bad", "gain", "profile", "applied", "good", "empty"):
            rect = self.panel_rects.get(name)
            if rect is None:
                continue
            x0, y0, x1, y1 = rect
            if x0 <= fx < x1 and y0 <= fy < y1:
                return name, int(fx - x0), int(fy - y0)
        return None

    def _canvas_xy_to_image_xy(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        panel = self._canvas_xy_to_panel_xy(x, y)
        if panel is None:
            return None
        name, lx, ly = panel
        if name not in {"bad", "gain", "applied"}:
            return None
        return lx, ly

    def _stop_all_dragging(self) -> None:
        self.dragging = False
        self.graph_dragging = False
        self.overall_gain_dragging = False

    def _window_xy_to_canvas_xy(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        if self.display_scale <= 0 or self.canvas_w <= 0 or self.canvas_h <= 0:
            return None
        fx = int(round(x / self.display_scale))
        fy = int(round(y / self.display_scale))
        if fx < 0 or fy < 0 or fx >= self.canvas_w or fy >= self.canvas_h:
            return None
        return fx, fy

    def _update_overall_gain_from_canvas_x(self, fx: int) -> None:
        rect = self.overall_gain_slider_rect
        if rect is None:
            return
        x0, _y0, x1, _y1 = rect
        if x1 <= x0:
            return
        fx_clamped = int(min(max(fx, x0), x1))
        frac = float(fx_clamped - x0) / float(x1 - x0)
        slider_value = int(round(frac * self.slider_max))
        self._on_overall_gain_slider(slider_value)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, _param: object) -> None:
        # Mouse events are handled in two layers:
        # 1) canvas-level controls (overall gain slider),
        # 2) per-panel editing interactions (paint/profile drag).
        canvas_xy = self._window_xy_to_canvas_xy(x, y)
        if canvas_xy is not None:
            fx, fy = canvas_xy
            slider_rect = self.overall_gain_slider_rect
            on_gain_slider = (
                slider_rect is not None
                and slider_rect[0] <= fx <= slider_rect[2]
                and slider_rect[1] <= fy <= slider_rect[3]
            )
        else:
            fx, fy = -1, -1
            on_gain_slider = False

        if event == cv2.EVENT_LBUTTONDOWN and on_gain_slider:
            self._clear_transient()
            self.overall_gain_dragging = True
            self._update_overall_gain_from_canvas_x(fx)
            return

        if self.overall_gain_dragging and event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
            if canvas_xy is not None:
                self._update_overall_gain_from_canvas_x(fx)
            return

        if self.overall_gain_dragging and event == cv2.EVENT_LBUTTONUP:
            self.overall_gain_dragging = False
            return

        panel = self._canvas_xy_to_panel_xy(x, y)
        panel_name: Optional[str] = None
        lx, ly = -1, -1
        if panel is not None:
            panel_name, lx, ly = panel
            if panel_name in {"bad", "gain", "applied"}:
                self.mouse_local_xy = (lx, ly)
            else:
                self.mouse_local_xy = None
        else:
            self.mouse_local_xy = None

        if event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:
                self._adjust_brush_radius(+2)
            else:
                self._adjust_brush_radius(-2)
            return

        if event == cv2.EVENT_LBUTTONDOWN and panel_name == "profile":
            self._clear_transient()
            self._push_undo()
            self.graph_dragging = True
            self.dragging = False
            self._apply_profile_drag(lx, ly)
            return

        local = (lx, ly) if panel_name in {"bad", "gain", "applied"} else None
        if local is None:
            if self.graph_dragging and event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
                if panel_name == "profile":
                    self._apply_profile_drag(lx, ly)
                return
            if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                self._stop_all_dragging()
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self._clear_transient()
            self._push_undo()
            self.dragging = True
            self.graph_dragging = False
            self.drag_sign = 1.0
            self._paint(local[0], local[1], self.drag_sign)
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            self._clear_transient()
            self._push_undo()
            self.dragging = True
            self.graph_dragging = False
            self.drag_sign = -1.0
            self._paint(local[0], local[1], self.drag_sign)
            return

        if event == cv2.EVENT_MOUSEMOVE:
            if self.graph_dragging and (flags & cv2.EVENT_FLAG_LBUTTON):
                if panel_name == "profile":
                    self._apply_profile_drag(lx, ly)
                return
            if self.dragging and (flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON)):
                self._paint(local[0], local[1], self.drag_sign)
            return

        if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self._stop_all_dragging()

    def _navigate_group(self, delta: int, force_discard: bool = False) -> None:
        if self.dirty and not force_discard:
            self._set_status("Unsaved edits. Use 's' to save, 'n' to save+next, or 'x' to discard+next.")
            return
        new_idx = self.group_idx + int(delta)
        if new_idx < 0 or new_idx >= len(self.groups):
            self._set_status("No more video groups in that direction.")
            return
        self._load_group(new_idx)

    def _smooth_gain(self) -> None:
        if self.gain is None:
            return
        k = _odd_kernel(self.args.smooth_kernel, fallback=15)
        if k <= 1:
            self._set_status("Smooth kernel <= 1; no smoothing applied.")
            return
        self._push_undo()
        self.gain = cv2.GaussianBlur(self.gain, (k, k), 0).astype(np.float32)
        self._enforce_mask_and_bounds()
        self.dirty = True
        self._set_status(f"Smoothed gain map with kernel {k}.")

    def _smooth_profile_line(self) -> None:
        """
        Smooth only the depth-vs-gain white line by smoothing the per-depth profile
        and applying a row-wise correction band across x.
        """
        if self.gain is None or self.mask is None or self.bad is None or self.good is None:
            return
        active_mask = self._active_mask()
        k = _odd_kernel(self.args.profile_smooth_kernel, fallback=31)
        if k <= 1:
            self._set_status("Profile smooth kernel <= 1; no line smoothing applied.")
            return

        self._push_undo()
        eff = self._effective_gain_map()
        prof_edit, _prof_ref = self._compute_depth_profiles(self.bad, self.good, eff, active_mask)
        prof_smooth = cv2.GaussianBlur(prof_edit.reshape(-1, 1), (1, k), 0).reshape(-1).astype(np.float32)
        delta_eff = (prof_smooth - prof_edit).astype(np.float32)

        row_resp = np.mean((active_mask * active_mask).astype(np.float32), axis=1)
        denom = float(max(self.global_gain, 1e-6))
        delta_base_row = np.zeros_like(delta_eff, dtype=np.float32)
        valid = row_resp > 1e-3
        delta_base_row[valid] = delta_eff[valid] / (denom * row_resp[valid])
        delta_base_row = np.clip(delta_base_row, -0.5, 0.5)

        self.gain = self.gain + delta_base_row.reshape(-1, 1) * active_mask
        self._enforce_mask_and_bounds()
        self.dirty = True
        self._set_status(f"Smoothed profile line with kernel {k}.")

    def _reset_gain(self) -> None:
        if self.gain_init is None:
            return
        self._push_undo()
        self.gain = self.gain_init.copy()
        self._enforce_mask_and_bounds()
        self.dirty = True
        self._set_status("Reset to initial map.")

    def _save_current_group(self) -> None:
        """
        Save the edited map in both targets expected by the training pipeline:
        - one full-video map for this pair
        - one center.npz per linked window sequence
        """
        if self.gain is None or self.mask is None:
            return

        active_mask = self._active_mask()
        effective_gain = self._effective_gain_map()
        save_gain_full = correction_to_saved_gain(effective_gain, self.args.save_direction).astype(np.float32)
        save_gain_full = np.clip(save_gain_full, self.args.gain_min, self.args.gain_max)

        # Save one full-video GT map as reference output.
        frame_mask = np.clip(active_mask, 0.0, 1.0).astype(self.dtype_np)
        frame_delta = (self.bad - self.good).astype(self.dtype_np) if self.bad is not None and self.good is not None else None
        _ensure_dir(os.path.dirname(self.current_group.frame_gt_path))
        save_kwargs = {
            "gain": save_gain_full.astype(self.dtype_np),
            "mask": frame_mask,
            "direction": np.array([str(self.args.save_direction)]),
            "overall_gain": np.array([float(self.global_gain)], dtype=np.float32),
        }
        if self.current_group.good_rel:
            save_kwargs["good_rel"] = np.array([self.current_group.good_rel])
        if self.current_group.bad_rel:
            save_kwargs["bad_rel"] = np.array([self.current_group.bad_rel])
        if frame_delta is None:
            np.savez_compressed(self.current_group.frame_gt_path, **save_kwargs)
        else:
            save_kwargs["delta"] = frame_delta
            np.savez_compressed(self.current_group.frame_gt_path, **save_kwargs)

        written = 0
        for seq in self.current_group.window_sequences:
            bad, good = self._load_window_center_frames(seq)
            h, w = bad.shape

            if save_gain_full.shape != (h, w):
                save_gain = cv2.resize(save_gain_full, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                mask = cv2.resize(active_mask, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            else:
                save_gain = save_gain_full
                mask = active_mask

            mask = np.clip(mask, 0.0, 1.0)
            delta = (bad - good).astype(np.float32)

            _ensure_dir(os.path.dirname(seq.gt_path))
            np.savez_compressed(
                seq.gt_path,
                gain=save_gain.astype(self.dtype_np),
                delta=delta.astype(self.dtype_np),
                mask=mask.astype(self.dtype_np),
            )
            written += 1

        self.dirty = False
        self._set_status(
            f"Saved full-video map + {written} window center.npz files for '{self.current_group.key}' "
            f"(direction={self.args.save_direction})."
        )
        print(
            f"[SAVE] video_group={self.current_group.key} "
            f"frame_gt={self.current_group.frame_gt_path} "
            f"window_gt_written={written} direction={self.args.save_direction}"
        )

    def _render(self) -> np.ndarray:
        """Render the 3x2 editor canvas plus status/control footer."""
        assert self.bad is not None and self.good is not None and self.gain is not None and self.mask is not None

        bad = self.bad
        good = self.good
        gain = self._effective_gain_map()
        mask = self._active_mask()
        applied = np.clip(bad * gain, 0.0, 1.0)

        bad_vis = _gray_to_bgr_u8(bad)
        good_vis = _gray_to_bgr_u8(good)
        applied_vis = _gray_to_bgr_u8(applied)

        gain_vis = self._gain_to_gray_vis(gain)
        profile_vis = self._render_gain_profile_panel(bad, good, gain, mask, h=bad_vis.shape[0], w=bad_vis.shape[1])
        empty_vis = np.zeros_like(profile_vis)

        if self.show_mask_outline and self.use_mask:
            mask_edge = cv2.Canny((self.mask * 255.0).astype(np.uint8), 60, 140)
            for vis in (bad_vis, applied_vis, good_vis):
                vis[mask_edge > 0] = (0, 0, 255)

        h, w = bad_vis.shape[:2]
        self.grid_w = 3 * w
        self.grid_h = 2 * h
        self.panel_rects = {
            "bad": (0, 0, w, h),
            "gain": (w, 0, 2 * w, h),
            "profile": (2 * w, 0, 3 * w, h),
            "applied": (0, h, w, 2 * h),
            "good": (w, h, 2 * w, 2 * h),
            "empty": (2 * w, h, 3 * w, 2 * h),
        }

        def add_title(img: np.ndarray, title: str) -> None:
            cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)

        add_title(bad_vis, "Bad Input")
        add_title(gain_vis, "Gain Map (Gray: 1.0 = No Effect)")
        add_title(profile_vis, "Normalized Depth vs Gain")
        add_title(applied_vis, "Bad * Gain")
        add_title(good_vis, "Good Input")
        add_title(empty_vis, "")

        top = np.hstack([bad_vis, gain_vis, profile_vis])
        bottom = np.hstack([applied_vis, good_vis, empty_vis])
        grid = np.vstack([top, bottom])
        for vx in (w, 2 * w):
            cv2.line(grid, (vx, 0), (vx, 2 * h - 1), (230, 230, 230), 1, cv2.LINE_AA)
        cv2.line(grid, (0, h), (3 * w - 1, h), (230, 230, 230), 1, cv2.LINE_AA)

        if self.mouse_local_xy is not None:
            ix, iy = self.mouse_local_xy
            for name in ("bad", "gain", "applied"):
                rect = self.panel_rects.get(name)
                if rect is None:
                    continue
                ox, oy, _, _ = rect
                if self.brush_mode == "horizontal":
                    y0 = max(0, iy - int(self.brush_radius))
                    y1 = min(h - 1, iy + int(self.brush_radius))
                    cv2.line(grid, (ox + 0, oy + iy), (ox + w - 1, oy + iy), (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.rectangle(grid, (ox + 0, oy + y0), (ox + w - 1, oy + y1), (200, 200, 200), 1, cv2.LINE_AA)
                else:
                    cv2.circle(grid, (ox + ix, oy + iy), int(self.brush_radius), (255, 255, 255), 1, cv2.LINE_AA)

        good_frame_path, _bad_frame_path = self.current_group.frame_pairs[self.frame_preview_idx]
        frame_name = os.path.basename(good_frame_path)
        gain_min = float(np.min(gain))
        gain_mean = float(np.mean(gain))
        gain_max = float(np.max(gain))

        den = float(np.sum(mask)) + 1e-6
        mae_in = float(np.sum(np.abs(bad - good) * mask) / den)
        mae_out = float(np.sum(np.abs(applied - good) * mask) / den)
        improve = mae_in - mae_out

        lines = [
            f"Video {self.group_idx + 1}/{len(self.groups)} | key: {self.current_group.key} | "
            f"Preview frame {self.frame_preview_idx + 1}/{len(self.current_group.frame_pairs)} ({frame_name})",
            f"Brush mode={self.brush_mode} radius={self.brush_radius} strength={self.brush_strength:.4f} | "
            f"Mask={'on' if self.use_mask else 'off'} | "
            f"Mask outline={'on' if self.show_mask_outline else 'off'} | "
            f"Overall gain knob={self.global_gain:.3f} | "
            f"Gain min/mean/max={gain_min:.3f}/{gain_mean:.3f}/{gain_max:.3f} | "
            f"MAE bad->good={mae_in:.4f} corrected->good={mae_out:.4f} (improve {improve:+.4f}) | "
            f"{'DIRTY' if self.dirty else 'saved'}",
        ]
        lines.append(
            f"Full-video GT: {self.current_group.frame_gt_path} | "
            f"Window sequences linked: {len(self.current_group.window_sequences)}"
        )
        if self.current_group.good_rel and self.current_group.bad_rel:
            lines.append(
                f"Pair good={self.current_group.good_rel} | bad={self.current_group.bad_rel}"
            )
        if self.loaded_from_gt_path:
            lines.append(f"Loaded existing map from: {self.loaded_from_gt_path}")
        if self.status_msg:
            lines.append(f"Status: {self.status_msg}")
        if self.show_help:
            lines.append(
                "Mouse: left=more gain, right=less gain, wheel=radius, left-drag plot=shape depth profile | "
                "Keys: [ ] radius, - = strength, t brush mode, m mask toggle, o outline toggle, z undo, b smooth map, "
                "k smooth line, r reset, 0 overall gain=1.0"
            )
            lines.append(
                "Keys: ,/. preview frame, s save, n save+next video, x discard+next video, "
                "p previous video, h help, q quit"
            )

        line_h = 20
        slider_band_h = 54
        top_pad = 12 + slider_band_h
        bottom_pad = 16
        info_h = max(122, top_pad + len(lines) * line_h + bottom_pad)
        canvas = np.zeros((grid.shape[0] + info_h, grid.shape[1], 3), dtype=np.uint8)
        canvas[: grid.shape[0], :] = grid

        info_top = grid.shape[0]
        slider_title = f"Overall Gain: {self.global_gain:.3f}"
        cv2.putText(
            canvas,
            slider_title,
            (10, info_top + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        slider_x0 = 12
        slider_y0 = info_top + 30
        slider_w = int(min(420, max(220, canvas.shape[1] - 24)))
        slider_h = 14
        slider_x1 = slider_x0 + slider_w
        slider_y1 = slider_y0 + slider_h
        self.overall_gain_slider_rect = (slider_x0, slider_y0, slider_x1, slider_y1)
        cv2.rectangle(canvas, (slider_x0, slider_y0), (slider_x1, slider_y1), (110, 110, 110), 1, cv2.LINE_AA)
        frac = float(self._gain_to_slider(self.global_gain)) / float(self.slider_max)
        knob_x = int(round(slider_x0 + frac * float(slider_w)))
        knob_x = int(min(max(knob_x, slider_x0 + 1), slider_x1 - 1))
        cv2.rectangle(canvas, (slider_x0 + 1, slider_y0 + 1), (knob_x, slider_y1 - 1), (120, 180, 240), -1)
        cv2.circle(canvas, (knob_x, (slider_y0 + slider_y1) // 2), 6, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{float(self.args.gain_min):.2f}",
            (slider_x0, slider_y1 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (185, 185, 185),
            1,
            cv2.LINE_AA,
        )
        gain_max_text = f"{float(self.args.gain_max):.2f}"
        (gm_w, _gm_h), _gm_base = cv2.getTextSize(gain_max_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(
            canvas,
            gain_max_text,
            (slider_x1 - gm_w, slider_y1 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (185, 185, 185),
            1,
            cv2.LINE_AA,
        )

        y0 = grid.shape[0] + top_pad
        for i, line in enumerate(lines):
            cv2.putText(
                canvas,
                line,
                (10, y0 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

        ch, cw = canvas.shape[:2]
        self.canvas_h = int(ch)
        self.canvas_w = int(cw)
        scale = min(1.0, self.args.max_display_width / float(cw), self.args.max_display_height / float(ch))
        self.display_scale = float(scale)
        if scale < 0.999:
            disp = cv2.resize(canvas, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_AREA)
        else:
            disp = canvas
        return disp

    def run(self) -> None:
        while True:
            frame = self._render()
            cv2.imshow(self.window_name, frame)
            key = cv2.waitKey(16) & 0xFF
            if key == 255:
                continue

            if key in (27, ord("q")):
                if self.dirty and not self.quit_armed:
                    self.quit_armed = True
                    self._set_status("Unsaved edits. Press q again to quit, or save with 's'.")
                    continue
                break

            self._clear_transient()

            if key in (ord("h"),):
                self.show_help = not self.show_help
                self._set_status("Toggled help text.")
            elif key == ord("m"):
                self._set_use_mask(not self.use_mask, mark_dirty=True)
            elif key == ord("o"):
                self._set_mask_outline(not self.show_mask_outline)
            elif key in (ord("["), ord("{")):
                self._adjust_brush_radius(-2)
            elif key in (ord("]"), ord("}")):
                self._adjust_brush_radius(+2)
            elif key in (ord("-"), ord("_")):
                self._adjust_brush_strength(1.0 / 1.2)
            elif key in (ord("="), ord("+")):
                self._adjust_brush_strength(1.2)
            elif key == ord("t"):
                self.brush_mode = "horizontal" if self.brush_mode == "round" else "round"
                self._set_status(f"Brush mode: {self.brush_mode}")
            elif key == ord("z"):
                self._undo()
            elif key == ord("b"):
                self._smooth_gain()
            elif key == ord("k"):
                self._smooth_profile_line()
            elif key == ord("r"):
                self._reset_gain()
            elif key == ord("0"):
                prev = self.global_gain
                self.global_gain = self._clip_gain_scalar(1.0)
                if abs(self.global_gain - prev) > 1e-6:
                    self.dirty = True
                self._set_status(f"Overall gain knob reset: {self.global_gain:.3f}")
            elif key == ord(","):
                self._set_preview_frame(self.frame_preview_idx - 1)
            elif key == ord("."):
                self._set_preview_frame(self.frame_preview_idx + 1)
            elif key == ord("s"):
                self._save_current_group()
            elif key == ord("n"):
                self._save_current_group()
                self._navigate_group(+1, force_discard=True)
            elif key == ord("x"):
                self._navigate_group(+1, force_discard=True)
            elif key == ord("p"):
                self._navigate_group(-1, force_discard=False)

        cv2.destroyWindow(self.window_name)


def _load_yaml_if_exists(path: Optional[str]) -> dict:
    if not path:
        return {}
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def resolve_defaults(args: argparse.Namespace) -> argparse.Namespace:
    cfg = _load_yaml_if_exists(args.cfg)
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}
    train_cfg = cfg.get("train", {}) if isinstance(cfg.get("train", {}), dict) else {}

    if not args.data_root and not args.dataset_root:
        preferred_dataset_root = os.path.normpath(DEFAULT_KOLLMANN_ALIGNED_EXPORT)
        if os.path.isdir(preferred_dataset_root):
            args.dataset_root = preferred_dataset_root
        else:
            args.data_root = data_cfg.get("root", None)
    if args.gain_min is None:
        args.gain_min = float(train_cfg.get("gain_min", 0.5))
    if args.gain_max is None:
        args.gain_max = float(train_cfg.get("gain_max", 2.0))

    if args.gain_min > args.gain_max:
        args.gain_min, args.gain_max = args.gain_max, args.gain_min

    if args.existing_direction is None:
        args.existing_direction = args.save_direction

    if args.prefer_existing is None:
        args.prefer_existing = bool(args.dataset_root)

    args.ratio_blur_kernel = _odd_kernel(args.ratio_blur_kernel, fallback=21)
    args.smooth_kernel = _odd_kernel(args.smooth_kernel, fallback=15)
    args.profile_smooth_kernel = _odd_kernel(args.profile_smooth_kernel, fallback=31)
    args.mask_close_kernel = _odd_kernel(args.mask_close_kernel, fallback=5)
    args.mask_blur_kernel = _odd_kernel(args.mask_blur_kernel, fallback=11)

    if args.dataset_root:
        if not args.gain_maps_root:
            args.gain_maps_root = os.path.join(args.dataset_root, "gain_maps")
        if not args.frame_cache_root:
            args.frame_cache_root = os.path.join(args.dataset_root, ".gain_editor_cache")
    return args


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Manual gain-map GUI for real paired ultrasound data (EchoNet-compatible NPZ output)."
    )
    ap.add_argument("--cfg", type=str, default="config/real_paired.yaml", help="Optional YAML config for defaults.")
    ap.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="Raw paired-video root like .../aligned_export with scene_###/{good,bad} videos.",
    )
    ap.add_argument(
        "--gain_maps_root",
        type=str,
        default=None,
        help="Where to save per-bad-video gain maps (default: <dataset_root>/gain_maps).",
    )
    ap.add_argument(
        "--frame_cache_root",
        type=str,
        default=None,
        help="Cache for preview PNG frames extracted from videos (default: <dataset_root>/.gain_editor_cache).",
    )
    ap.add_argument(
        "--video_extensions",
        nargs="*",
        default=["*.mp4", "*.avi", "*.mov", "*.mkv", "*.mpg", "*.mpeg", "*.m4v"],
        help="Video extensions for --dataset_root mode.",
    )
    ap.add_argument("--preview_max_frames", type=int, default=0, help="0=all preview frames per video pair.")
    ap.add_argument("--preview_frame_stride", type=int, default=1, help="Preview decoding stride.")
    ap.add_argument("--preview_fps", type=float, default=25.0, help="Fallback preview fps metadata.")

    ap.add_argument("--data_root", type=str, default=None, help="Dataset root containing frames/<split>/{good,bad}.")
    ap.add_argument("--split", type=str, default="train", help="Split name under frames/ (train/val/test).")
    ap.add_argument("--start_index", type=int, default=0, help="Start video-group index.")

    ap.add_argument("--gain_min", type=float, default=None, help="Correction gain lower bound.")
    ap.add_argument("--gain_max", type=float, default=None, help="Correction gain upper bound.")
    ap.add_argument(
        "--save_direction",
        choices=("degradation", "correction"),
        default="correction",
        help="NPZ gain direction to save. GUI edits correction gain by default.",
    )
    ap.add_argument(
        "--existing_direction",
        choices=("degradation", "correction"),
        default=None,
        help="Direction used to interpret existing NPZ gain maps (default: same as --save_direction).",
    )

    ap.add_argument(
        "--init_mode",
        choices=("ratio", "ones"),
        default="ones",
        help="Initial map for a new video (default ones = neutral gray/no effect).",
    )
    prefer_existing_group = ap.add_mutually_exclusive_group()
    prefer_existing_group.add_argument(
        "--prefer_existing",
        dest="prefer_existing",
        action="store_true",
        help="If existing NPZ exists, initialize from it.",
    )
    prefer_existing_group.add_argument(
        "--no_prefer_existing",
        dest="prefer_existing",
        action="store_false",
        help="Do not initialize from existing NPZ maps even if they are present.",
    )
    ap.add_argument("--only_missing", action="store_true", help="Only include videos with missing GT NPZ outputs.")

    ap.add_argument("--ratio_blur_kernel", type=int, default=31, help="Odd Gaussian kernel for ratio init.")
    ap.add_argument("--smooth_kernel", type=int, default=17, help="Odd Gaussian kernel for key 'b' smoothing.")
    ap.add_argument(
        "--profile_smooth_kernel",
        type=int,
        default=31,
        help="Odd Gaussian kernel for key 'k' white-line/profile smoothing.",
    )

    ap.add_argument("--mask_mode", choices=("auto", "ones"), default="auto", help="Mask generation mode.")
    ap.add_argument("--mask_threshold", type=float, default=0.02, help="Foreground threshold for auto mask.")
    ap.add_argument("--mask_close_kernel", type=int, default=5, help="Odd kernel for mask closing.")
    ap.add_argument("--mask_blur_kernel", type=int, default=13, help="Odd kernel for soft mask blur.")
    ap.add_argument(
        "--use_mask",
        action="store_true",
        help="Apply the foreground mask during editing/render/save (default: off, can toggle in GUI).",
    )
    outline_group = ap.add_mutually_exclusive_group()
    outline_group.add_argument(
        "--show_mask_outline",
        dest="show_mask_outline",
        action="store_true",
        help="Start with red outline drawn around mask boundaries (default: off).",
    )
    outline_group.add_argument(
        "--no_mask_outline",
        dest="show_mask_outline",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    ap.set_defaults(show_mask_outline=False, prefer_existing=None)

    ap.add_argument("--brush_radius", type=int, default=24, help="Initial brush radius.")
    ap.add_argument("--brush_strength", type=float, default=0.045, help="Initial brush step per mouse move.")
    ap.add_argument(
        "--brush_mode",
        choices=("round", "horizontal"),
        default="round",
        help="Initial brush mode. Toggle in UI with 't'.",
    )
    ap.add_argument("--max_undo", type=int, default=30, help="Undo stack size.")

    ap.add_argument("--dtype", choices=("float16", "float32"), default="float16", help="NPZ storage dtype.")
    ap.add_argument("--window_name", type=str, default="Manual Gain Map Editor")
    ap.add_argument("--max_display_width", type=int, default=1680, help="Display resize cap width.")
    ap.add_argument("--max_display_height", type=int, default=980, help="Display resize cap height.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args = resolve_defaults(args)

    groups: List[VideoGroup]
    if args.dataset_root:
        if not os.path.isdir(args.dataset_root):
            raise RuntimeError(f"dataset_root does not exist: {args.dataset_root}")
        groups = collect_video_groups_from_dataset_videos(
            dataset_root=args.dataset_root,
            gain_maps_root=args.gain_maps_root,
            frame_cache_root=args.frame_cache_root,
            extensions=args.video_extensions,
        )
    else:
        if not args.data_root:
            raise RuntimeError(
                "Could not resolve --data_root. Pass it explicitly or set data.root in --cfg."
            )
        if not os.path.isdir(args.data_root):
            raise RuntimeError(f"data_root does not exist: {args.data_root}")
        groups = collect_video_groups(args.data_root, args.split)

    def group_has_missing_gt(group: VideoGroup) -> bool:
        if not os.path.isfile(group.frame_gt_path):
            return True
        return any(not os.path.isfile(seq.gt_path) for seq in group.window_sequences)

    if args.only_missing:
        groups = [g for g in groups if group_has_missing_gt(g)]

    if not groups:
        raise RuntimeError("No video groups to edit after filtering.")

    total_frames = int(sum(len(g.frame_pairs) for g in groups))
    total_windows = int(sum(len(g.window_sequences) for g in groups))
    frame_info = (
        f"{total_frames} paired frames total"
        if total_frames > 0
        else "preview frames decoded lazily"
    )
    print(
        f"[INFO] Found {len(groups)} paired full-video groups "
        f"({frame_info}, {total_windows} linked windows) "
        f"({'dataset_root mode' if args.dataset_root else f'split={args.split}'})."
    )
    print(
        f"[INFO] Saving NPZ gain direction='{args.save_direction}', "
        f"gain range=[{args.gain_min:.3f}, {args.gain_max:.3f}], dtype={args.dtype}."
    )
    print(f"[INFO] Existing-map preload: {'enabled' if args.prefer_existing else 'disabled'}.")
    if args.dataset_root:
        print(f"[INFO] Gain maps root: {args.gain_maps_root}")
        print(f"[INFO] Frame cache root: {args.frame_cache_root}")

    editor = GainMapEditor(args=args, groups=groups)
    editor.run()


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:
        print(f"[ERROR] {ex}", file=sys.stderr)
        sys.exit(1)
