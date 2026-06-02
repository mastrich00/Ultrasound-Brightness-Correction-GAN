#!/usr/bin/env python3
"""
Export gain maps saved by prepare_echonet_curved_pairs.py as PNG images.

This script reads the stored degrade GT files and writes gain-map PNGs that can
be used directly in figures (for example in a thesis).

Expected inputs under --data_root:
  windows/<split>/degrade_gt/<video_id>/seq_XXXXX/center.npz
  clips/<split>/degrade_gt/<video_id>.npz

It also supports projects where the above lives under:
  derived/windows/... and/or derived/clips/...

Example:
  python scripts/export_echonet_gain_maps_png.py ^
    --data_root data/echonet_derived ^
    --split val ^
    --source both ^
    --num 12 ^
    --selection largest_effect ^
    --colormap gray ^
    --out_dir previews/echonet_gain_maps_val
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class GainMapSample:
    source: str  # windows or clips
    split: str
    video_id: str
    seq_name: str
    gt_path: str
    gain: np.ndarray  # [H,W], float32
    mask: np.ndarray  # [H,W], float32 in [0,1]
    score: float  # mean |gain - 1| over mask


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser in one place to keep `main()` focused on workflow."""
    ap = argparse.ArgumentParser(description="Export gain maps from EchoNet degrade_gt NPZ files as PNG.")
    ap.add_argument("--data_root", type=str, default="data/echonet_derived")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    ap.add_argument(
        "--source",
        type=str,
        default="both",
        choices=["windows", "clips", "both"],
        help="Which degrade_gt source to export.",
    )
    ap.add_argument(
        "--selection",
        type=str,
        default="largest_effect",
        choices=["largest_effect", "random", "first"],
        help="How to pick samples before applying --num.",
    )
    ap.add_argument("--num", type=int, default=12, help="Number of PNG maps to export. <=0 means all.")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument(
        "--map_mode",
        type=str,
        default="degradation",
        choices=["degradation", "correction"],
        help="degradation=stored map (good->bad), correction=inverse map (bad->good).",
    )
    ap.add_argument(
        "--neutralize_background",
        action="store_true",
        help="Force pixels outside mask to neutral gain=1.0 before visualization.",
    )
    ap.add_argument(
        "--render_mode",
        type=str,
        default="grayscale",
        choices=["binary_bw", "grayscale", "colormap"],
        help="binary_bw gives strict black/white. grayscale and colormap are continuous.",
    )
    ap.add_argument(
        "--colormap",
        type=str,
        default="gray",
        help="Used only when --render_mode colormap. One of: gray, turbo, jet, inferno, viridis, magma, plasma.",
    )
    ap.add_argument(
        "--neutral_eps",
        type=float,
        default=0.03,
        help="Inside-mask |gain-1| <= neutral_eps is treated as neutral and reassigned.",
    )
    ap.add_argument("--gain_vmin", type=float, default=None, help="Optional fixed lower display bound.")
    ap.add_argument("--gain_vmax", type=float, default=None, help="Optional fixed upper display bound.")
    ap.add_argument("--out_dir", type=str, default="previews/echonet_gain_maps")
    return ap


def _resolve_source_roots(data_root: str, source: str) -> dict[str, str]:
    wanted = ["windows", "clips"] if source == "both" else [source]
    roots: dict[str, str] = {}
    for src in wanted:
        candidates = [
            os.path.join(data_root, src),
            os.path.join(data_root, "derived", src),
        ]
        for cand in candidates:
            if os.path.isdir(cand):
                roots[src] = cand
                break
    if not roots:
        raise FileNotFoundError(
            f"No source folders found under '{data_root}'. "
            "Expected windows/ or clips/ (or derived/windows and derived/clips)."
        )
    return roots


def _collect_gt_paths(source_root: str, source: str, split: str) -> List[str]:
    patterns = {
        "windows": os.path.join(source_root, split, "degrade_gt", "*", "seq_*", "center.npz"),
        "clips": os.path.join(source_root, split, "degrade_gt", "*.npz"),
    }
    if source not in patterns:
        raise ValueError(f"Unsupported source: {source}")
    pattern = patterns[source]
    return sorted(glob.glob(pattern))


def _parse_ids_from_path(gt_path: str, source: str) -> Tuple[str, str]:
    if source == "windows":
        parent = os.path.dirname(gt_path)
        seq_name = os.path.basename(parent)
        video_id = os.path.basename(os.path.dirname(parent))
    elif source == "clips":
        seq_name = ""
        video_id = os.path.splitext(os.path.basename(gt_path))[0]
    else:
        raise ValueError(f"Unsupported source: {source}")
    return video_id, seq_name


def _load_gain_and_mask(gt_path: str, map_mode: str, neutralize_background: bool) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(gt_path) as d:
        if "gain" not in d:
            raise RuntimeError(f"Missing 'gain' in {gt_path}")
        gain = d["gain"].astype(np.float32)
        mask = d["mask"].astype(np.float32) if "mask" in d else np.ones_like(gain, dtype=np.float32)

    gain = np.squeeze(gain)
    mask = np.squeeze(mask)
    if gain.ndim != 2 or mask.ndim != 2:
        raise RuntimeError(f"Expected 2D gain/mask in {gt_path}, got {gain.shape} and {mask.shape}")

    if gain.shape != mask.shape:
        mask = cv2.resize(mask, (gain.shape[1], gain.shape[0]), interpolation=cv2.INTER_NEAREST)

    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
    gain = gain.astype(np.float32)

    if map_mode == "correction":
        gain = 1.0 / np.clip(gain, 1e-4, None)

    if neutralize_background:
        gain = (1.0 + mask * (gain - 1.0)).astype(np.float32)

    return gain, mask


def _effect_score(gain: np.ndarray, mask: np.ndarray) -> float:
    delta = np.abs(gain.astype(np.float32) - 1.0)
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    denom = float(np.sum(m))
    if denom <= 1e-6:
        return float(np.mean(delta))
    return float(np.sum(delta * m) / denom)


def _fixed_apex_from_shape(h: int, w: int) -> tuple[float, float]:
    """
    Fixed apex definition requested by user:
    start at top-middle and move 5 pixels down.
    """
    x0 = float(0.5 * (w - 1))
    y0 = float(min(max(0, h - 1), 5))
    return x0, y0


def _build_cone_inside_from_mask(
    mask: np.ndarray, thr: float = 0.02, half_angle_deg: float = 45.0
) -> np.ndarray:
    """
    Build a geometric cone interior from mask support:
    - fixed apex at top-center, shifted 5 px down
    - enforce fixed sector angle (default: 90 deg total = +/-45 deg)
    - keep radial span that contains content
    """
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    support = (m > float(thr)).astype(np.uint8)
    if not np.any(support):
        return support.astype(bool)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=8)
    if num > 1:
        k = int(1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        support = (labels == k).astype(np.uint8)

    h, w = support.shape
    x0, y0 = _fixed_apex_from_shape(h, w)
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
    )
    dy = yy - float(y0)
    rr = np.sqrt((xx - float(x0)) ** 2 + (yy - float(y0)) ** 2)

    valid = support > 0
    r_min = float(rr[valid].min())
    r_max = float(rr[valid].max())
    tan_half = float(np.tan(np.deg2rad(float(half_angle_deg))))
    angle_ok = (dy >= 0.0) & (np.abs(xx - float(x0)) <= (dy * tan_half + 1e-6))
    radial_ok = (rr >= max(0.0, r_min - 1.0)) & (rr <= (r_max + 1.0))
    return (angle_ok & radial_ok)


def _remove_neutral_inside(gain: np.ndarray, mask: np.ndarray, neutral_eps: float) -> np.ndarray:
    """
    Remove near-neutral (gain≈1.0) spots inside the cone by snapping them to the
    nearest non-neutral side (<1 or >1).
    """
    eps = max(0.0, float(neutral_eps))
    if eps <= 0.0:
        return gain.astype(np.float32, copy=True)

    g = gain.astype(np.float32, copy=True)
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    inside = _build_cone_inside_from_mask(m, thr=0.02, half_angle_deg=45.0)
    if not np.any(inside):
        return g

    low = inside & (g < (1.0 - eps))
    high = inside & (g > (1.0 + eps))
    neutral = inside & (~low) & (~high)
    if not np.any(neutral):
        return g

    if np.any(low) and np.any(high):
        low_fill = float(np.median(g[low]))
        high_fill = float(np.median(g[high]))
        dist_to_low = cv2.distanceTransform((~low).astype(np.uint8), cv2.DIST_L2, 3)
        dist_to_high = cv2.distanceTransform((~high).astype(np.uint8), cv2.DIST_L2, 3)
        choose_high = dist_to_high < dist_to_low
        g[neutral & choose_high] = high_fill
        g[neutral & (~choose_high)] = low_fill
    elif np.any(high):
        g[neutral] = float(np.median(g[high]))
    elif np.any(low):
        g[neutral] = float(np.median(g[low]))
    else:
        # Extremely rare: whole inside region is neutral. Use a simple vertical split.
        row_idx = np.broadcast_to(np.arange(g.shape[0], dtype=np.int32)[:, None], g.shape)
        y_mid = int(np.median(np.where(inside)[0]))
        g[neutral & (row_idx >= y_mid)] = 1.0 + max(eps, 0.08)
        g[neutral & (row_idx < y_mid)] = 1.0 - max(eps, 0.08)

    return g


def _choose_samples(
    samples: List[GainMapSample], selection: str, num: int, seed: int
) -> List[GainMapSample]:
    if selection == "largest_effect":
        ordered = sorted(samples, key=lambda s: s.score, reverse=True)
    elif selection == "random":
        ordered = list(samples)
        rnd = random.Random(seed)
        rnd.shuffle(ordered)
    elif selection == "first":
        ordered = sorted(samples, key=lambda s: (s.source, s.video_id, s.seq_name, s.gt_path))
    else:
        raise ValueError(f"Unknown selection: {selection}")

    if num <= 0:
        return ordered
    return ordered[: min(num, len(ordered))]


def _resolve_display_range(
    selected: List[GainMapSample], gain_vmin: float | None, gain_vmax: float | None
) -> Tuple[float, float]:
    if not selected:
        raise RuntimeError("No selected samples to resolve display range.")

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


def _gain_to_u8(gain: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    g = np.clip(gain.astype(np.float32), vmin, vmax)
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
    return (np.clip(norm, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _gain_to_binary_bw(gain: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # Binary export: cone interior is either white (gain>=1) or black (gain<1).
    out = np.zeros(gain.shape, dtype=np.uint8)
    inside = _build_cone_inside_from_mask(mask, thr=0.02, half_angle_deg=45.0)
    out[inside & (gain >= 1.0)] = 255
    return out


def _u8_to_png_image(map_u8: np.ndarray, colormap: str) -> np.ndarray:
    cmap = colormap.lower().strip()
    if cmap == "gray":
        return map_u8

    cmap_lut = {
        "turbo": getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET),
        "jet": cv2.COLORMAP_JET,
        "inferno": getattr(cv2, "COLORMAP_INFERNO", cv2.COLORMAP_JET),
        "viridis": getattr(cv2, "COLORMAP_VIRIDIS", cv2.COLORMAP_JET),
        "magma": getattr(cv2, "COLORMAP_MAGMA", cv2.COLORMAP_JET),
        "plasma": getattr(cv2, "COLORMAP_PLASMA", cv2.COLORMAP_JET),
    }
    if cmap not in cmap_lut:
        raise ValueError(
            f"Unsupported --colormap '{colormap}'. "
            f"Use one of: {', '.join(sorted(cmap_lut.keys()) + ['gray'])}"
        )
    return cv2.applyColorMap(map_u8, cmap_lut[cmap])


def _safe_name(text: str) -> str:
    out = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def _collect_raw_items(source_roots: dict[str, str], split: str) -> List[Tuple[str, str]]:
    """Return (source, npz_path) tuples in deterministic order."""
    raw_items: List[Tuple[str, str]] = []
    for src, root in source_roots.items():
        gt_paths = _collect_gt_paths(root, src, split)
        raw_items.extend((src, p) for p in gt_paths)
    return raw_items


def _prepare_samples(
    raw_items: List[Tuple[str, str]],
    split: str,
    map_mode: str,
    neutralize_background: bool,
) -> Tuple[List[GainMapSample], int]:
    """Load and validate gain maps. Invalid files are counted and skipped."""
    prepared: List[GainMapSample] = []
    skipped = 0
    for src, gt_path in raw_items:
        try:
            video_id, seq_name = _parse_ids_from_path(gt_path, src)
            gain, mask = _load_gain_and_mask(
                gt_path=gt_path,
                map_mode=map_mode,
                neutralize_background=neutralize_background,
            )
            score = _effect_score(gain, mask)
            prepared.append(
                GainMapSample(
                    source=src,
                    split=split,
                    video_id=video_id,
                    seq_name=seq_name,
                    gt_path=gt_path,
                    gain=gain,
                    mask=mask,
                    score=score,
                )
            )
        except Exception as exc:
            skipped += 1
            print(f"[WARN] skip {gt_path}: {exc}")
    return prepared, skipped


def _render_gain_map(
    sample: GainMapSample,
    render_mode: str,
    colormap: str,
    neutral_eps: float,
    vmin: float,
    vmax: float,
) -> np.ndarray:
    """Convert one gain map sample to its final export image."""
    gain_for_vis = _remove_neutral_inside(gain=sample.gain, mask=sample.mask, neutral_eps=neutral_eps)
    if render_mode == "binary_bw":
        return _gain_to_binary_bw(gain_for_vis, sample.mask)

    map_u8 = _gain_to_u8(gain_for_vis, vmin=vmin, vmax=vmax)
    if render_mode == "grayscale":
        return map_u8
    return _u8_to_png_image(map_u8, colormap=colormap)


def _output_name(sample: GainMapSample, rank: int) -> str:
    parts = [f"{rank:03d}", sample.source, sample.split, _safe_name(sample.video_id)]
    if sample.seq_name:
        parts.append(_safe_name(sample.seq_name))
    return "_".join(parts) + ".png"


def main() -> None:
    args = _build_arg_parser().parse_args()

    source_roots = _resolve_source_roots(args.data_root, args.source)
    raw_items = _collect_raw_items(source_roots, args.split)

    # Stage 1: discover all candidate degrade_gt files.
    if not raw_items:
        raise RuntimeError(
            f"No degrade_gt NPZ files found for split='{args.split}' under '{args.data_root}'."
        )

    # Stage 2: load + validate gain/mask content.
    prepared, skipped = _prepare_samples(
        raw_items=raw_items,
        split=args.split,
        map_mode=args.map_mode,
        neutralize_background=bool(args.neutralize_background),
    )

    if not prepared:
        raise RuntimeError("No valid gain maps could be prepared.")

    # Stage 3: choose which samples to export.
    selected = _choose_samples(prepared, selection=args.selection, num=args.num, seed=args.seed)
    if not selected:
        raise RuntimeError("No samples selected.")

    if args.render_mode in ("grayscale", "colormap"):
        vmin, vmax = _resolve_display_range(selected, gain_vmin=args.gain_vmin, gain_vmax=args.gain_vmax)
    else:
        vmin, vmax = 0.0, 0.0

    maps_dir = os.path.join(args.out_dir, "maps")
    os.makedirs(maps_dir, exist_ok=True)

    manifest = []
    neutral_eps = float(args.neutral_eps)
    for i, sample in enumerate(selected):
        vis = _render_gain_map(
            sample=sample,
            render_mode=args.render_mode,
            colormap=args.colormap,
            neutral_eps=neutral_eps,
            vmin=vmin,
            vmax=vmax,
        )
        out_name = _output_name(sample, rank=i)
        out_path = os.path.join(maps_dir, out_name)

        if not cv2.imwrite(out_path, vis):
            raise RuntimeError(f"Failed to write image: {out_path}")

        manifest.append(
            {
                "rank": i,
                "source": sample.source,
                "split": sample.split,
                "video_id": sample.video_id,
                "seq_name": sample.seq_name,
                "score_mean_abs_gain_delta_masked": float(sample.score),
                "gt_path": sample.gt_path,
                "output_png": out_path,
            }
        )
        print(f"[{i + 1:03d}/{len(selected):03d}] wrote {out_path}")

    manifest_path = os.path.join(args.out_dir, "manifest_gain_maps.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "data_root": args.data_root,
                "split": args.split,
                "source": args.source,
                "source_roots": source_roots,
                "selection": args.selection,
                "num_requested": int(args.num),
                "num_exported": int(len(selected)),
                "prepared_total": int(len(prepared)),
                "skipped_total": int(skipped),
                "map_mode": args.map_mode,
                "neutralize_background": bool(args.neutralize_background),
                "neutral_eps": float(args.neutral_eps),
                "render_mode": args.render_mode,
                "colormap": args.colormap,
                "gain_display_range": [float(vmin), float(vmax)] if args.render_mode != "binary_bw" else None,
                "examples": manifest,
            },
            f,
            indent=2,
        )

    print("\nDone.")
    print(f"Exported PNG maps: {len(selected)}")
    print(f"Prepared total: {len(prepared)}  Skipped: {skipped}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
