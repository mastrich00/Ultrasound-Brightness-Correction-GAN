#!/usr/bin/env python3
"""
Manual alignment UI for paired ultrasound videos.

Expected layout:
  dataset_root/
    scene_001/
      good/*.mp4|*.avi|...
      bad/*.mp4|*.avi|...

For each (good, bad) pair, this tool lets you adjust:
  - temporal frame offset (bad index relative to good index)
  - affine transform on bad frame (shift/rotation/scale/shear)
  - perspective-like keystone warp (x/y)
  - edge handling (constant/replicate/reflect/wrap) + optional auto-zoom

Display columns:
  [GOOD] [BAD transformed] [OVERLAY] [ABS DIFF]

Export:
  - By default, after UI closes the script exports aligned videos to
    <dataset_root>/aligned_export using saved transforms.
  - Use --skip_export to disable.
  - Use --export_only to export directly from an existing alignment JSON.

Controls:
  - `,` / `.` : previous / next preview frame index
  - `a` / `d` : temporal offset -1 / +1
  - `A` / `D` : temporal offset -5 / +5
  - `j` / `l` : x shift -1 / +1
  - `J` / `L` : x shift -5 / +5
  - `i` / `k` : y shift -1 / +1
  - `I` / `K` : y shift -5 / +5
  - `c` / `v` : rotation -0.5 / +0.5 deg (`C` / `V`: -2 / +2 deg)
  - `w` / `e` : scale_x -0.01 / +0.01 (`W` / `E`: -0.05 / +0.05)
  - `g` / `h` : scale_y -0.01 / +0.01 (`G` / `H`: -0.05 / +0.05)
  - `y` / `u` : shear_x -0.01 / +0.01 (`Y` / `U`: -0.05 / +0.05)
  - `o` / `p` : shear_y -0.01 / +0.01 (`O` / `P`: -0.05 / +0.05)
  - `1` / `2` : keystone_x -1 / +1 px
  - `3` / `4` : keystone_y -1 / +1 px
  - `b`       : cycle border mode
  - `z`       : toggle auto-zoom (remove invalid border area)
  - `t`       : toggle full overlay (all labels + info panel)
  - `m`       : toggle control help lines (when overlay is visible)
  - `[` / `]` : overlay alpha -0.05 / +0.05
  - `r`       : reset current pair alignment
  - `s`       : save current pair (stay)
  - `n`       : save current pair and go to next
  - `x`       : skip pair (next without saving)
  - `q`       : quit
"""

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def draw_cross_lines(
    img: np.ndarray,
    x: Optional[float] = None,
    y: Optional[float] = None,
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 1,
) -> None:
    """
    Draw one vertical and one horizontal line on `img` in-place.

    - x, y: pixel position or normalized fraction (0.0..1.0). If None -> center.
    - color: BGR tuple (default red).
    - thickness: line thickness in pixels.
    """
    h, w = img.shape[:2]

    # resolve x
    if x is None:
        xi = w // 2
    else:
        if 0.0 <= x <= 1.0:
            xi = int(round(x * (w - 1)))
        else:
            xi = int(round(x))
            xi = max(0, min(w - 1, xi))

    # resolve y
    if y is None:
        yi = h // 2
    else:
        if 0.0 <= y <= 1.0:
            yi = int(round(y * (h - 1)))
        else:
            yi = int(round(y))
            yi = max(0, min(h - 1, yi))

    cv2.line(img, (xi, 0), (xi, h - 1), color, thickness, lineType=cv2.LINE_AA)
    cv2.line(img, (0, yi), (w - 1, yi), color, thickness, lineType=cv2.LINE_AA)

def collect_videos(folder: str, extensions: List[str]) -> List[str]:
    files: List[str] = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder, ext)))
    # Deduplicate while preserving sort order.
    uniq = []
    seen = set()
    for p in sorted(files):
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            uniq.append(ap)
    return uniq


def build_scene_pairs(
    dataset_root: str,
    extensions: List[str],
    scene_good_overrides: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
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

        # map by basename without extension
        good_by_name = {os.path.splitext(os.path.basename(p))[0]: p for p in good_videos}
        bad_by_name = {os.path.splitext(os.path.basename(p))[0]: p for p in bad_videos}

        # keep exact-name matches first
        used_good = set()
        used_bad = set()
        shared = sorted(set(good_by_name.keys()) & set(bad_by_name.keys()))
        for name in shared:
            g = good_by_name[name]
            b = bad_by_name[name]
            entries.append(
                {
                    "scene": scene,
                    "good_path": g,
                    "bad_path": b,
                    "good_rel": os.path.relpath(g, dataset_root),
                    "bad_rel": os.path.relpath(b, dataset_root),
                }
            )
            used_good.add(g)
            used_bad.add(b)

        # remaining bads -> pair them all to one chosen good (anchor)
        remaining_bad = [p for p in bad_videos if p not in used_bad]
        if remaining_bad:
            # choose a single good for this scene:
            # - if scene override exists, use it when available
            # - else fall back to random (existing behavior)
            anchor_good = None
            if scene_good_overrides and scene in scene_good_overrides:
                preferred_rel = os.path.normpath(scene_good_overrides[scene])
                preferred_abs = os.path.normpath(
                    os.path.abspath(os.path.join(dataset_root, preferred_rel))
                )
                good_lookup = {
                    os.path.normpath(os.path.abspath(p)): p for p in good_videos
                }
                anchor_good = good_lookup.get(preferred_abs)
                if anchor_good is None:
                    print(
                        f"[WARN] Preferred good video from alignment JSON not found for {scene}: "
                        f"{preferred_rel}. Falling back to random."
                    )

            if anchor_good is None:
                anchor_good = random.choice(good_videos)
            for b in remaining_bad:
                entries.append(
                    {
                        "scene": scene,
                        "good_path": anchor_good,
                        "bad_path": b,
                        "good_rel": os.path.relpath(anchor_good, dataset_root),
                        "bad_rel": os.path.relpath(b, dataset_root),
                    }
                )

    return entries


def _resolve_sar_ratio(cap: cv2.VideoCapture) -> Tuple[float, float, float]:
    sar_num_prop = getattr(cv2, "CAP_PROP_SAR_NUM", None)
    sar_den_prop = getattr(cv2, "CAP_PROP_SAR_DEN", None)
    if sar_num_prop is None or sar_den_prop is None:
        return 1.0, 1.0, 1.0

    sar_num = float(cap.get(sar_num_prop))
    sar_den = float(cap.get(sar_den_prop))
    if (
        not np.isfinite(sar_num)
        or not np.isfinite(sar_den)
        or sar_num <= 0.0
        or sar_den <= 0.0
    ):
        return 1.0, 1.0, 1.0

    sar_ratio = float(sar_num / sar_den)
    if not np.isfinite(sar_ratio) or sar_ratio <= 0.0:
        return 1.0, 1.0, 1.0
    return sar_ratio, sar_num, sar_den


def _resize_interp(src_w: int, src_h: int, dst_w: int, dst_h: int) -> int:
    src_area = max(1, src_w) * max(1, src_h)
    dst_area = max(1, dst_w) * max(1, dst_h)
    return cv2.INTER_AREA if dst_area < src_area else cv2.INTER_LINEAR


def fit_frame_to_canvas(gray: np.ndarray, target_w: int, target_h: int, mode: str = "letterbox") -> np.ndarray:
    src_h, src_w = gray.shape[:2]
    if src_w == target_w and src_h == target_h:
        return gray

    if mode == "stretch":
        interp = _resize_interp(src_w, src_h, target_w, target_h)
        return cv2.resize(gray, (target_w, target_h), interpolation=interp)

    if mode != "letterbox":
        raise ValueError(f"Unsupported resize mode: {mode}")

    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    interp = _resize_interp(src_w, src_h, new_w, new_h)
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)

    out = np.zeros((target_h, target_w), dtype=gray.dtype)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    out[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return out


def read_video_gray(
    video_path: str,
    max_frames: int = 0,
    apply_sar_correction: bool = True,
) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    sar_ratio = 1.0
    sar_num = 1.0
    sar_den = 1.0
    if apply_sar_correction:
        sar_ratio, sar_num, sar_den = _resolve_sar_ratio(cap)

    printed_sar_note = False
    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if apply_sar_correction and abs(sar_ratio - 1.0) > 1e-3:
            src_h, src_w = gray.shape[:2]
            corrected_w = max(1, int(round(float(src_w) * sar_ratio)))
            if corrected_w != src_w:
                gray = cv2.resize(
                    gray,
                    (corrected_w, src_h),
                    interpolation=_resize_interp(src_w, src_h, corrected_w, src_h),
                )
                if not printed_sar_note:
                    print(
                        f"  [SAR] {os.path.basename(video_path)} "
                        f"{sar_num:.0f}:{sar_den:.0f} -> width {src_w}->{corrected_w}"
                    )
                    printed_sar_note = True
        frames.append(gray)
        if max_frames > 0 and len(frames) >= max_frames:
            break
    cap.release()
    return frames, float(fps)


BORDER_MODES = {
    "constant": cv2.BORDER_CONSTANT,
    "replicate": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT,
    "reflect101": cv2.BORDER_REFLECT_101,
    "wrap": cv2.BORDER_WRAP,
}


def _normalize_border_mode(mode: str) -> str:
    """Guard against invalid values in older/manual JSON files."""
    return mode if mode in BORDER_MODES else "replicate"


def parse_alignment_state(
    raw: Optional[Dict[str, object]],
    preview_idx_default: int,
) -> Dict[str, object]:
    """
    Parse persisted alignment fields into a fully populated mutable state dict.
    Keeping this in one place avoids subtle drift between UI and export behavior.
    """
    data = raw or {}
    return {
        "frame_offset": int(data.get("frame_offset", 0)),
        "x_shift": float(data.get("x_shift", 0.0)),
        "y_shift": float(data.get("y_shift", 0.0)),
        "rot_deg": float(data.get("rot_deg", 0.0)),
        "scale_x": float(data.get("scale_x", 1.0)),
        "scale_y": float(data.get("scale_y", 1.0)),
        "shear_x": float(data.get("shear_x", 0.0)),
        "shear_y": float(data.get("shear_y", 0.0)),
        "keystone_x": float(data.get("keystone_x", 0.0)),
        "keystone_y": float(data.get("keystone_y", 0.0)),
        "border_mode": _normalize_border_mode(str(data.get("border_mode", "replicate"))),
        "auto_zoom": bool(data.get("auto_zoom", False)),
        "alpha": float(data.get("alpha", 0.5)),
        "preview_idx": int(data.get("preview_idx", preview_idx_default)),
    }


def build_affine_matrix(
    width: int,
    height: int,
    x_shift: float,
    y_shift: float,
    rot_deg: float,
    scale_x: float,
    scale_y: float,
    shear_x: float,
    shear_y: float,
) -> np.ndarray:
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5

    theta = np.deg2rad(rot_deg)
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    S = np.array([[scale_x, 0.0], [0.0, scale_y]], dtype=np.float32)
    Hs = np.array([[1.0, shear_x], [shear_y, 1.0]], dtype=np.float32)

    A = (R @ Hs @ S).astype(np.float32)
    center = np.array([cx, cy], dtype=np.float32)
    t = center - (A @ center) + np.array([x_shift, y_shift], dtype=np.float32)

    M = np.array(
        [
            [A[0, 0], A[0, 1], t[0]],
            [A[1, 0], A[1, 1], t[1]],
        ],
        dtype=np.float32,
    )
    return M


def build_keystone_perspective(width: int, height: int, kx: float, ky: float) -> np.ndarray:
    src = np.array(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [0.0 + kx, 0.0 + ky],
            [float(width - 1) - kx, 0.0 - ky],
            [float(width - 1) + kx, float(height - 1) + ky],
            [0.0 - kx, float(height - 1) - ky],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst)


def apply_transform(
    img: np.ndarray,
    x_shift: float,
    y_shift: float,
    rot_deg: float,
    scale_x: float,
    scale_y: float,
    shear_x: float,
    shear_y: float,
    key_x: float,
    key_y: float,
    border_mode_name: str,
    auto_zoom: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    border_mode = BORDER_MODES.get(border_mode_name, cv2.BORDER_REPLICATE)

    M = build_affine_matrix(
        width=w,
        height=h,
        x_shift=x_shift,
        y_shift=y_shift,
        rot_deg=rot_deg,
        scale_x=scale_x,
        scale_y=scale_y,
        shear_x=shear_x,
        shear_y=shear_y,
    )

    transformed = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=0,
    )
    valid_mask = cv2.warpAffine(
        np.full((h, w), 255, dtype=np.uint8),
        M,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if abs(key_x) > 1e-6 or abs(key_y) > 1e-6:
        P = build_keystone_perspective(w, h, kx=key_x, ky=key_y)
        transformed = cv2.warpPerspective(
            transformed,
            P,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=border_mode,
            borderValue=0,
        )
        valid_mask = cv2.warpPerspective(
            valid_mask,
            P,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    if auto_zoom:
        ys, xs = np.where(valid_mask > 0)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            crop = transformed[y0:y1, x0:x1]
            if crop.size > 0:
                transformed = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
                valid_mask = np.full((h, w), 255, dtype=np.uint8)

    return transformed, valid_mask


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def to_bgr(gray: np.ndarray, ensure_u8: bool = False) -> np.ndarray:
    if ensure_u8 and gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def draw_text_block(img: np.ndarray, lines: List[str], x: int = 12, y0: int = 20) -> None:
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    line_h = 20
    max_w = 0
    for line in lines:
        (w, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        max_w = max(max_w, w)

    pad = 8
    x0 = max(0, x - pad)
    y_top = max(0, y0 - 16)
    y_bottom = min(img.shape[0] - 1, y0 + line_h * len(lines) + 4)
    x1 = min(img.shape[1] - 1, x + max_w + pad)

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y_top), (x1, y_bottom), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    y = y0
    for line in lines:
        # dark outline + bright text for readability on any background
        cv2.putText(img, line, (x, y), font, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_h


def build_instruction_lines(
    idx: int,
    total: int,
    scene: str,
    good_rel: str,
    bad_rel: str,
    g_idx: int,
    g_last: int,
    b_idx: int,
    b_last: int,
    status: str,
    frame_offset: int,
    x_shift: float,
    y_shift: float,
    rot_deg: float,
    scale_x: float,
    scale_y: float,
    shear_x: float,
    shear_y: float,
    keystone_x: float,
    keystone_y: float,
    border_mode: str,
    auto_zoom: bool,
    valid_ratio: float,
    alpha: float,
    show_controls_help: bool,
) -> List[str]:
    lines = [
        f"Pair {idx}/{total}  scene={scene}",
        f"good={good_rel}",
        f"bad={bad_rel}",
        f"frame good={g_idx}/{g_last}  bad={b_idx}/{b_last}  {status}",
        (
            f"off={frame_offset}  x={x_shift:.2f} y={y_shift:.2f}  rot={rot_deg:.2f}  "
            f"sx={scale_x:.3f} sy={scale_y:.3f}"
        ),
        (
            f"shx={shear_x:.3f} shy={shear_y:.3f}  keyx={keystone_x:.2f} keyy={keystone_y:.2f}  "
            f"border={border_mode} auto_zoom={auto_zoom}"
        ),
        f"valid={valid_ratio:.3f}  alpha={alpha:.2f}",
        f"Controls help: {'ON' if show_controls_help else 'OFF'} (press m to toggle)",
    ]
    if show_controls_help:
        lines.extend(
            [
                "Display: t full overlay on/off, m help-lines on/off",
                "Frames: ,/.   Offset: a/d (+-1), A/D (+-5)",
                "Shift: j/l x, i/k y    Rotate: c/v (+-0.5), C/V (+-2.0)",
                "Scale: w/e x, g/h y    Shear: y/u x, o/p y    Keystone: 1/2 x, 3/4 y",
                "Fill: b border mode, z auto-zoom, [/] alpha",
                "Save: s save, n save+next, x skip, r reset, q quit",
            ]
        )
    return lines


def build_video_writer(path: str, width: int, height: int, fps: float, fourcc: str) -> cv2.VideoWriter:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), float(max(1e-6, fps)), (width, height), True)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open output writer: {path}")
    return writer


def alignment_key(good_rel: str, bad_rel: str) -> str:
    return f"{good_rel}||{bad_rel}"


def load_alignment_json(path: str) -> Dict[str, Dict[str, object]]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    items = payload.get("items", [])
    out: Dict[str, Dict[str, object]] = {}
    for it in items:
        k = alignment_key(it["good_rel"], it["bad_rel"])
        out[k] = it
    return out


def load_scene_good_overrides_from_alignment_json(path: str) -> Dict[str, str]:
    saved = load_alignment_json(path)
    if not saved:
        return {}

    scene_good_counts: Dict[str, Counter] = defaultdict(Counter)
    for it in saved.values():
        scene = str(it.get("scene", "")).strip()
        good_rel = str(it.get("good_rel", "")).strip()
        if not scene or not good_rel:
            continue
        scene_good_counts[scene][good_rel] += 1

    overrides: Dict[str, str] = {}
    for scene, ctr in scene_good_counts.items():
        # deterministic pick: most frequent good_rel, then lexicographic tie-break
        chosen_good_rel = sorted(ctr.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        overrides[scene] = chosen_good_rel
    return overrides


def save_alignment_json(path: str, items_map: Dict[str, Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    items = [items_map[k] for k in sorted(items_map.keys())]
    payload = {
        "version": 1,
        "updated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "num_items": len(items),
        "items": items,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _resolve_out_index(src_len: int, idx: int, policy: str) -> Optional[int]:
    if 0 <= idx < src_len:
        return idx
    if policy == "black":
        return None
    if policy == "clamp":
        return max(0, min(src_len - 1, idx))
    if policy == "skip_end":
        return None
    return None


def export_aligned_videos(
    pair_entries: List[Dict[str, str]],
    align_json: str,
    export_root: str,
    fourcc: str,
    export_ext: str,
    out_of_range_policy: str,
    copy_good: bool,
    apply_sar_correction: bool,
    bad_resize_mode: str,
) -> None:
    saved = load_alignment_json(align_json)
    ensure_dir(export_root)

    ok_count = 0
    skip_count = 0
    fail_count = 0

    for i, meta in enumerate(pair_entries, start=1):
        good_rel = meta["good_rel"]
        bad_rel = meta["bad_rel"]
        key = alignment_key(good_rel, bad_rel)
        params = saved.get(key)
        if not params:
            skip_count += 1
            print(f"[{i}/{len(pair_entries)}] SKIP (no saved alignment): {bad_rel}")
            continue

        try:
            good_frames, good_fps = read_video_gray(
                meta["good_path"],
                max_frames=0,
                apply_sar_correction=apply_sar_correction,
            )
            bad_frames, bad_fps = read_video_gray(
                meta["bad_path"],
                max_frames=0,
                apply_sar_correction=apply_sar_correction,
            )
            if not good_frames or not bad_frames:
                raise RuntimeError("Empty decoded frames.")

            H, W = good_frames[0].shape
            bad_frames = [fit_frame_to_canvas(b, W, H, mode=bad_resize_mode) for b in bad_frames]

            good_out_rel_noext, _ = os.path.splitext(good_rel)
            bad_out_rel_noext, _ = os.path.splitext(bad_rel)
            ext = export_ext if export_ext.startswith(".") else f".{export_ext}"

            good_out = os.path.join(export_root, good_out_rel_noext + ext)
            bad_out = os.path.join(export_root, bad_out_rel_noext + ext)

            # Reuse the same parser as the UI so persisted values are interpreted identically.
            state = parse_alignment_state(params, preview_idx_default=0)

            writer_good = None
            if copy_good:
                writer_good = build_video_writer(good_out, W, H, good_fps, fourcc)
            writer_bad = build_video_writer(bad_out, W, H, good_fps if good_fps > 0 else bad_fps, fourcc)

            written = 0
            for g_idx, g in enumerate(good_frames):
                b_idx = g_idx + int(state["frame_offset"])
                b_idx_resolved = _resolve_out_index(len(bad_frames), b_idx, out_of_range_policy)
                if b_idx_resolved is None:
                    if out_of_range_policy == "skip_end":
                        break
                    bad_t = np.zeros((H, W), dtype=np.uint8)
                else:
                    bad_src = bad_frames[b_idx_resolved]
                    bad_t, _ = apply_transform(
                        bad_src,
                        x_shift=float(state["x_shift"]),
                        y_shift=float(state["y_shift"]),
                        rot_deg=float(state["rot_deg"]),
                        scale_x=float(state["scale_x"]),
                        scale_y=float(state["scale_y"]),
                        shear_x=float(state["shear_x"]),
                        shear_y=float(state["shear_y"]),
                        key_x=float(state["keystone_x"]),
                        key_y=float(state["keystone_y"]),
                        border_mode_name=str(state["border_mode"]),
                        auto_zoom=bool(state["auto_zoom"]),
                    )

                if writer_good is not None:
                    writer_good.write(to_bgr(g, ensure_u8=True))
                writer_bad.write(to_bgr(bad_t, ensure_u8=True))
                written += 1

            if writer_good is not None:
                writer_good.release()
            writer_bad.release()

            ok_count += 1
            print(f"[{i}/{len(pair_entries)}] OK  {bad_rel}  frames={written}")
        except Exception as exc:
            fail_count += 1
            print(f"[{i}/{len(pair_entries)}] FAIL {bad_rel} -> {exc}")

    print("\n=== Export summary ===")
    print(f"Pairs total: {len(pair_entries)}")
    print(f"Exported:    {ok_count}")
    print(f"Skipped:     {skip_count}")
    print(f"Failed:      {fail_count}")
    print(f"Export root: {os.path.abspath(export_root)}")


def run_alignment_ui(
    pair_entries: List[Dict[str, str]],
    json_path: str,
    max_frames: int,
    apply_sar_correction: bool,
    bad_resize_mode: str,
    window_name: str = "Manual Good/Bad Alignment",
) -> None:
    saved = load_alignment_json(json_path)
    show_overlay = True
    show_controls_help = True

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1700, 700)

    idx = 0
    while idx < len(pair_entries):
        meta = pair_entries[idx]
        good_rel = meta["good_rel"]
        bad_rel = meta["bad_rel"]
        key = alignment_key(good_rel, bad_rel)

        print(f"\n[{idx + 1}/{len(pair_entries)}] scene={meta['scene']}")
        print(f"  good: {good_rel}")
        print(f"  bad : {bad_rel}")
        if apply_sar_correction:
            print("  decode: SAR correction ON")
        print(f"  bad resize mode: {bad_resize_mode}")

        try:
            good_frames, _ = read_video_gray(
                meta["good_path"],
                max_frames=max_frames,
                apply_sar_correction=apply_sar_correction,
            )
            bad_frames, _ = read_video_gray(
                meta["bad_path"],
                max_frames=max_frames,
                apply_sar_correction=apply_sar_correction,
            )
        except Exception as exc:
            print(f"  [FAIL] {exc}")
            idx += 1
            continue

        if not good_frames or not bad_frames:
            print("  [SKIP] One of the videos has no decodable frames.")
            idx += 1
            continue

        H, W = good_frames[0].shape
        bad_frames = [fit_frame_to_canvas(b, W, H, mode=bad_resize_mode) for b in bad_frames]

        preview_idx_default = min(len(good_frames), len(bad_frames)) // 2
        # `state` is intentionally mutable so key handlers can update values in-place.
        state = parse_alignment_state(saved.get(key), preview_idx_default=preview_idx_default)
        state["preview_idx"] = clamp(int(state["preview_idx"]), 0, len(good_frames) - 1)

        def save_current() -> None:
            saved[key] = {
                "scene": meta["scene"],
                "good_rel": good_rel,
                "bad_rel": bad_rel,
                "frame_offset": int(state["frame_offset"]),
                "x_shift": float(state["x_shift"]),
                "y_shift": float(state["y_shift"]),
                "rot_deg": float(state["rot_deg"]),
                "scale_x": float(state["scale_x"]),
                "scale_y": float(state["scale_y"]),
                "shear_x": float(state["shear_x"]),
                "shear_y": float(state["shear_y"]),
                "keystone_x": float(state["keystone_x"]),
                "keystone_y": float(state["keystone_y"]),
                "border_mode": str(state["border_mode"]),
                "auto_zoom": bool(state["auto_zoom"]),
                "alpha": float(state["alpha"]),
                "preview_idx": int(state["preview_idx"]),
            }
            save_alignment_json(json_path, saved)

        while True:
            g_idx = clamp(int(state["preview_idx"]), 0, len(good_frames) - 1)
            b_idx = g_idx + int(state["frame_offset"])

            good = good_frames[g_idx]
            if 0 <= b_idx < len(bad_frames):
                bad = bad_frames[b_idx]
            else:
                bad = np.zeros_like(good)

            bad_shifted, valid_mask = apply_transform(
                bad,
                x_shift=float(state["x_shift"]),
                y_shift=float(state["y_shift"]),
                rot_deg=float(state["rot_deg"]),
                scale_x=float(state["scale_x"]),
                scale_y=float(state["scale_y"]),
                shear_x=float(state["shear_x"]),
                shear_y=float(state["shear_y"]),
                key_x=float(state["keystone_x"]),
                key_y=float(state["keystone_y"]),
                border_mode_name=str(state["border_mode"]),
                auto_zoom=bool(state["auto_zoom"]),
            )

            alpha = float(state["alpha"])
            overlay = cv2.addWeighted(to_bgr(good), 1.0 - alpha, to_bgr(bad_shifted), alpha, 0.0)

            diff = cv2.absdiff(good, bad_shifted)
            diff_color = cv2.applyColorMap(diff, cv2.COLORMAP_TURBO)

            left = to_bgr(good)
            mid = to_bgr(bad_shifted)
            canvas = np.hstack([left, mid, overlay, diff_color])

            status = "in-range" if (0 <= b_idx < len(bad_frames)) else "bad idx out-of-range (black frame)"
            valid_ratio = float(valid_mask.mean() / 255.0)
            if show_overlay:
                pane_w = left.shape[1]
                pane_labels = ["GOOD", "BAD (TRANSFORMED)", "OVERLAY", "ABS DIFF"]
                for pi, label in enumerate(pane_labels):
                    tx = pi * pane_w + 12
                    ty = 22
                    cv2.putText(
                        canvas,
                        label,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 0),
                        3,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        canvas,
                        label,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (50, 255, 50),
                        1,
                        cv2.LINE_AA,
                    )

                lines = build_instruction_lines(
                    idx=idx + 1,
                    total=len(pair_entries),
                    scene=meta["scene"],
                    good_rel=good_rel,
                    bad_rel=bad_rel,
                    g_idx=g_idx,
                    g_last=len(good_frames) - 1,
                    b_idx=b_idx,
                    b_last=len(bad_frames) - 1,
                    status=status,
                    frame_offset=int(state["frame_offset"]),
                    x_shift=float(state["x_shift"]),
                    y_shift=float(state["y_shift"]),
                    rot_deg=float(state["rot_deg"]),
                    scale_x=float(state["scale_x"]),
                    scale_y=float(state["scale_y"]),
                    shear_x=float(state["shear_x"]),
                    shear_y=float(state["shear_y"]),
                    keystone_x=float(state["keystone_x"]),
                    keystone_y=float(state["keystone_y"]),
                    border_mode=str(state["border_mode"]),
                    auto_zoom=bool(state["auto_zoom"]),
                    valid_ratio=valid_ratio,
                    alpha=alpha,
                    show_controls_help=show_controls_help,
                )
                draw_text_block(canvas, lines)

            # Draw center crosshair into GOOD and transformed BAD panes for fast visual alignment.
            pane_w = left.shape[1]
            draw_cross_lines(canvas[:, :pane_w], color=(0, 0, 255), thickness=2)
            draw_cross_lines(canvas[:, pane_w : 2 * pane_w], color=(0, 0, 255), thickness=2)
            cv2.imshow(window_name, canvas)

            keycode = cv2.waitKey(0)
            if keycode < 0:
                continue

            # Convert to char when possible.
            ch = chr(keycode & 0xFF) if (keycode & 0xFF) != 255 else ""

            # Keyboard control loop: update state in-place, render again, save on demand.
            if ch == ",":
                state["preview_idx"] = clamp(int(state["preview_idx"]) - 1, 0, len(good_frames) - 1)
            elif ch == ".":
                state["preview_idx"] = clamp(int(state["preview_idx"]) + 1, 0, len(good_frames) - 1)
            elif ch == "a":
                state["frame_offset"] = int(state["frame_offset"]) - 1
            elif ch == "d":
                state["frame_offset"] = int(state["frame_offset"]) + 1
            elif ch == "A":
                state["frame_offset"] = int(state["frame_offset"]) - 5
            elif ch == "D":
                state["frame_offset"] = int(state["frame_offset"]) + 5
            elif ch == "j":
                state["x_shift"] = float(state["x_shift"]) - 1.0
            elif ch == "l":
                state["x_shift"] = float(state["x_shift"]) + 1.0
            elif ch == "J":
                state["x_shift"] = float(state["x_shift"]) - 5.0
            elif ch == "L":
                state["x_shift"] = float(state["x_shift"]) + 5.0
            elif ch == "i":
                state["y_shift"] = float(state["y_shift"]) - 1.0
            elif ch == "k":
                state["y_shift"] = float(state["y_shift"]) + 1.0
            elif ch == "I":
                state["y_shift"] = float(state["y_shift"]) - 5.0
            elif ch == "K":
                state["y_shift"] = float(state["y_shift"]) + 5.0
            elif ch == "c":
                state["rot_deg"] = float(state["rot_deg"]) - 0.5
            elif ch == "v":
                state["rot_deg"] = float(state["rot_deg"]) + 0.5
            elif ch == "C":
                state["rot_deg"] = float(state["rot_deg"]) - 2.0
            elif ch == "V":
                state["rot_deg"] = float(state["rot_deg"]) + 2.0
            elif ch == "w":
                state["scale_x"] = max(0.2, float(state["scale_x"]) - 0.01)
            elif ch == "e":
                state["scale_x"] = min(5.0, float(state["scale_x"]) + 0.01)
            elif ch == "W":
                state["scale_x"] = max(0.2, float(state["scale_x"]) - 0.05)
            elif ch == "E":
                state["scale_x"] = min(5.0, float(state["scale_x"]) + 0.05)
            elif ch == "g":
                state["scale_y"] = max(0.2, float(state["scale_y"]) - 0.01)
            elif ch == "h":
                state["scale_y"] = min(5.0, float(state["scale_y"]) + 0.01)
            elif ch == "G":
                state["scale_y"] = max(0.2, float(state["scale_y"]) - 0.05)
            elif ch == "H":
                state["scale_y"] = min(5.0, float(state["scale_y"]) + 0.05)
            elif ch == "y":
                state["shear_x"] = max(-2.0, float(state["shear_x"]) - 0.01)
            elif ch == "u":
                state["shear_x"] = min(2.0, float(state["shear_x"]) + 0.01)
            elif ch == "Y":
                state["shear_x"] = max(-2.0, float(state["shear_x"]) - 0.05)
            elif ch == "U":
                state["shear_x"] = min(2.0, float(state["shear_x"]) + 0.05)
            elif ch == "o":
                state["shear_y"] = max(-2.0, float(state["shear_y"]) - 0.01)
            elif ch == "p":
                state["shear_y"] = min(2.0, float(state["shear_y"]) + 0.01)
            elif ch == "O":
                state["shear_y"] = max(-2.0, float(state["shear_y"]) - 0.05)
            elif ch == "P":
                state["shear_y"] = min(2.0, float(state["shear_y"]) + 0.05)
            elif ch == "1":
                state["keystone_x"] = float(state["keystone_x"]) - 1.0
            elif ch == "2":
                state["keystone_x"] = float(state["keystone_x"]) + 1.0
            elif ch == "3":
                state["keystone_y"] = float(state["keystone_y"]) - 1.0
            elif ch == "4":
                state["keystone_y"] = float(state["keystone_y"]) + 1.0
            elif ch == "b":
                mode_names = list(BORDER_MODES.keys())
                current_mode = str(state["border_mode"])
                mode_idx = mode_names.index(current_mode) if current_mode in mode_names else 0
                state["border_mode"] = mode_names[(mode_idx + 1) % len(mode_names)]
            elif ch == "z":
                state["auto_zoom"] = not bool(state["auto_zoom"])
            elif ch == "t":
                show_overlay = not show_overlay
            elif ch == "m":
                show_controls_help = not show_controls_help
            elif ch == "[":
                state["alpha"] = max(0.0, float(state["alpha"]) - 0.05)
            elif ch == "]":
                state["alpha"] = min(1.0, float(state["alpha"]) + 0.05)
            elif ch == "r":
                # Keep current preview frame; reset only alignment controls.
                state = parse_alignment_state(
                    raw=None,
                    preview_idx_default=int(state["preview_idx"]),
                )
            elif ch == "s":
                save_current()
                print("  [SAVED]")
            elif ch == "n":
                save_current()
                print("  [SAVED] moving to next")
                idx += 1
                break
            elif ch == "x":
                print("  [SKIP] moving to next")
                idx += 1
                break
            elif ch == "q":
                print("Quit requested.")
                cv2.destroyWindow(window_name)
                return
            else:
                # Ignore unknown keys.
                pass

    cv2.destroyWindow(window_name)
    print("\nDone. Alignment file:")
    print(f"  {os.path.abspath(json_path)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, required=True, help="Root with scene_*/{good,bad} folders.")
    ap.add_argument(
        "--extensions",
        nargs="*",
        default=["*.mp4", "*.avi", "*.mov", "*.mkv", "*.mpg", "*.mpeg", "*.m4v"],
    )
    ap.add_argument(
        "--align_json",
        type=str,
        default=None,
        help="Output alignment JSON path. Default: <dataset_root>/manual_alignment.json",
    )
    ap.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="Optional frame cap per video for preview (0 = load full video).",
    )
    ap.add_argument(
        "--no_sar_correction",
        action="store_true",
        help="Disable sample-aspect-ratio correction during decode (OpenCV uses raw pixels).",
    )
    ap.add_argument(
        "--bad_resize_mode",
        type=str,
        choices=["letterbox", "stretch"],
        default="letterbox",
        help="How to map bad frames onto good frame size before alignment.",
    )
    ap.add_argument(
        "--export_out_root",
        type=str,
        default=None,
        help="Export root for aligned videos. Default: <dataset_root>/aligned_export",
    )
    ap.add_argument(
        "--skip_export",
        action="store_true",
        help="Do not auto-export after UI.",
    )
    ap.add_argument(
        "--export_only",
        action="store_true",
        help="Skip UI and export videos using existing alignment JSON.",
    )
    ap.add_argument(
        "--export_fourcc",
        type=str,
        default="mp4v",
        help="FOURCC for export writer (default: mp4v).",
    )
    ap.add_argument(
        "--export_ext",
        type=str,
        default=".mp4",
        help="Export extension (default: .mp4).",
    )
    ap.add_argument(
        "--out_of_range_policy",
        type=str,
        choices=["clamp", "black", "skip_end"],
        default="clamp",
        help="How to handle bad frame index outside source range during export.",
    )
    ap.add_argument(
        "--no_copy_good",
        action="store_true",
        help="Only export aligned bad videos (do not write good copies).",
    )
    args = ap.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    if not os.path.isdir(dataset_root):
        print(f"dataset_root does not exist: {dataset_root}", file=sys.stderr)
        sys.exit(1)

    align_json = args.align_json or os.path.join(dataset_root, "manual_alignment.json")
    scene_good_overrides = None
    if args.export_only:
        scene_good_overrides = load_scene_good_overrides_from_alignment_json(align_json)

    pairs = build_scene_pairs(
        dataset_root=dataset_root,
        extensions=args.extensions,
        scene_good_overrides=scene_good_overrides,
    )
    if not pairs:
        print("No good/bad video pairs found under dataset_root.", file=sys.stderr)
        sys.exit(1)

    export_root = os.path.abspath(args.export_out_root or os.path.join(dataset_root, "aligned_export"))

    print(f"Found {len(pairs)} pairs.")
    print(f"Alignment JSON: {os.path.abspath(align_json)}")
    print(f"Export root:    {export_root}")

    if not args.export_only:
        run_alignment_ui(
            pair_entries=pairs,
            json_path=align_json,
            max_frames=max(0, int(args.max_frames)),
            apply_sar_correction=(not args.no_sar_correction),
            bad_resize_mode=args.bad_resize_mode,
        )

    if not args.skip_export:
        export_aligned_videos(
            pair_entries=pairs,
            align_json=align_json,
            export_root=export_root,
            fourcc=args.export_fourcc,
            export_ext=args.export_ext,
            out_of_range_policy=args.out_of_range_policy,
            copy_good=(not args.no_copy_good),
            apply_sar_correction=(not args.no_sar_correction),
            bad_resize_mode=args.bad_resize_mode,
        )


if __name__ == "__main__":
    main()
