#!/usr/bin/env python3
"""
Generate clean synthetic TGC gain maps for thesis figures.

Design goals:
- Apex fixed at top-center + 5 px
- 90 degree view (±45 degree)
- Clean, concentric TGC rows (8 bands by default)
- Gain sampling consistent with prepare_echonet_curved_pairs.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

TGC_SLIDER_BANDS = 8


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _build_severity_schedule(
    n_items: int, severity_weights: tuple[float, float, float], rng: random.Random
) -> list[str]:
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
    return float(rng.uniform(0.68, 1.32))


def _sample_band_profile(rng: random.Random, severity: str, n_bands: int) -> np.ndarray:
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
        out = out + (0.75 * min_step) * np.array(
            [1.0 if (i % 2 == 0) else -1.0 for i in range(n_bands)], dtype=np.float32
        )
    out = np.clip(out, 0.55, 1.75)
    if float(np.max(np.abs(out - 1.0))) < min_peak:
        idx_hi = rng.randrange(n_bands)
        idx_lo = int((idx_hi + n_bands // 2) % n_bands)
        out[idx_hi] = np.clip(1.0 + min_peak, 0.55, 1.75)
        out[idx_lo] = np.clip(1.0 - min_peak, 0.55, 1.75)
    return out.astype(np.float32)


def _build_fixed_cone(h: int, w: int, apex_y: float, half_angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    x0 = float(0.5 * (w - 1))
    y0 = float(apex_y)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    dx = xx - x0
    dy = yy - y0
    rr = np.sqrt(dx * dx + dy * dy)
    tan_half = float(np.tan(np.deg2rad(float(half_angle_deg))))
    angle_ok = (dy >= 0.0) & (np.abs(dx) <= (dy * tan_half + 1e-6))
    r_max = max(1.0, float(h - 1) - y0)
    radial_ok = rr <= (r_max + 1e-6)
    inside = angle_ok & radial_ok
    depth = np.clip(rr / max(r_max, 1e-6), 0.0, 1.0).astype(np.float32)
    return inside, depth


def _build_clean_gain_map(
    inside: np.ndarray,
    depth: np.ndarray,
    global_gain: float,
    band_gains: np.ndarray,
    neutral_eps: float,
    radial_blur_sigma: float,
) -> np.ndarray:
    n_bands = int(band_gains.shape[0])
    sigma = max(0.0, float(radial_blur_sigma))
    if sigma <= 0.0:
        band_idx = np.floor(depth * n_bands).astype(np.int32)
        band_idx = np.clip(band_idx, 0, n_bands - 1)
        profile = band_gains[band_idx]
    else:
        # Build a high-res 1D radial profile and blur only along depth.
        # This smooths row transitions without softening cone corners.
        n_samples = max(2048, n_bands * 256)
        depth_1d = (np.arange(n_samples, dtype=np.float32) + 0.5) / float(n_samples)
        idx_1d = np.floor(depth_1d * n_bands).astype(np.int32)
        idx_1d = np.clip(idx_1d, 0, n_bands - 1)
        step_profile = band_gains[idx_1d].astype(np.float32)

        sigma_samples = sigma * (float(n_samples) / float(n_bands))
        blur_1d = cv2.GaussianBlur(
            step_profile.reshape(1, -1),
            ksize=(0, 0),
            sigmaX=max(sigma_samples, 1e-6),
            sigmaY=0.0,
            borderType=cv2.BORDER_REPLICATE,
        ).reshape(-1)

        idx_map = np.clip((depth * float(n_samples - 1)).astype(np.int32), 0, n_samples - 1)
        profile = blur_1d[idx_map]

    gain = np.clip(global_gain * profile, 0.6, 1.6).astype(np.float32)

    # Keep inside non-neutral so each row is visibly bright/dark.
    eps = max(0.0, float(neutral_eps))
    near = inside & (np.abs(gain - 1.0) < eps)
    if np.any(near):
        gain[near & (gain >= 1.0)] = 1.0 + eps
        gain[near & (gain < 1.0)] = 1.0 - eps

    out = np.ones_like(gain, dtype=np.float32)
    out[inside] = gain[inside]
    return out


def _gain_to_u8(gain: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    g = np.clip(gain.astype(np.float32), float(vmin), float(vmax))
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate clean top-center 90-degree TGC gain maps.")
    ap.add_argument("--out_dir", type=str, default="previews/tgc_gain_maps_topcenter")
    ap.add_argument("--num", type=int, default=12)
    ap.add_argument("--height", type=int, default=112)
    ap.add_argument("--width", type=int, default=112)
    ap.add_argument("--apex_y", type=float, default=5.0, help="Fixed apex y in pixels from top.")
    ap.add_argument("--half_angle_deg", type=float, default=45.0, help="45 => 90 degree total view.")
    ap.add_argument("--bands", type=int, default=TGC_SLIDER_BANDS)
    ap.add_argument(
        "--severity_weights",
        nargs=3,
        type=float,
        metavar=("MILD", "MEDIUM", "STRONG"),
        default=[1.0, 2.0, 10.0],
    )
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--neutral_eps", type=float, default=0.0)
    ap.add_argument(
        "--radial_blur_sigma",
        type=float,
        default=0.35,
        help="Radial blur sigma in band-width units. 0 keeps hard row edges.",
    )
    ap.add_argument("--gain_vmin", type=float, default=0.6)
    ap.add_argument("--gain_vmax", type=float, default=1.6)
    args = ap.parse_args()

    if args.num <= 0:
        raise ValueError("--num must be > 0")
    if args.height < 16 or args.width < 16:
        raise ValueError("height/width too small")
    if args.bands < 2:
        raise ValueError("--bands must be >= 2")

    out_dir = Path(args.out_dir)
    maps_dir = out_dir / "maps"
    npz_dir = out_dir / "npz"
    _ensure_dir(maps_dir)
    _ensure_dir(npz_dir)

    rng = random.Random(int(args.seed))
    severity_weights = tuple(float(x) for x in args.severity_weights)
    schedule = _build_severity_schedule(int(args.num), severity_weights, rng)

    inside, depth = _build_fixed_cone(
        h=int(args.height),
        w=int(args.width),
        apex_y=float(args.apex_y),
        half_angle_deg=float(args.half_angle_deg),
    )

    manifest = []
    for i, severity in enumerate(schedule):
        global_gain = _sample_global_gain(rng, severity)
        band_gains = _sample_band_profile(rng, severity=severity, n_bands=int(args.bands))
        gain = _build_clean_gain_map(
            inside=inside,
            depth=depth,
            global_gain=float(global_gain),
            band_gains=band_gains,
            neutral_eps=float(args.neutral_eps),
            radial_blur_sigma=float(args.radial_blur_sigma),
        )

        u8 = _gain_to_u8(gain, vmin=float(args.gain_vmin), vmax=float(args.gain_vmax))
        out_name = f"{i:03d}_{severity}.png"
        out_path = maps_dir / out_name
        ok = cv2.imwrite(str(out_path), u8)
        if not ok:
            raise RuntimeError(f"Failed to write image: {out_path}")

        npz_path = npz_dir / f"{i:03d}_{severity}.npz"
        np.savez_compressed(
            str(npz_path),
            gain=gain.astype(np.float32),
            mask=inside.astype(np.float32),
            depth=depth.astype(np.float32),
            global_gain=np.array([global_gain], dtype=np.float32),
            band_gains=band_gains.astype(np.float32),
            apex_xy=np.array([0.5 * (args.width - 1), float(args.apex_y)], dtype=np.float32),
            half_angle_deg=np.array([float(args.half_angle_deg)], dtype=np.float32),
        )

        manifest.append(
            {
                "index": i,
                "severity": severity,
                "global_gain": float(global_gain),
                "band_gains": [float(x) for x in band_gains.tolist()],
                "output_png": str(out_path),
                "output_npz": str(npz_path),
            }
        )
        print(f"[{i + 1:03d}/{len(schedule):03d}] wrote {out_path}")

    summary = {
        "num": int(args.num),
        "shape": [int(args.height), int(args.width)],
        "apex_y": float(args.apex_y),
        "half_angle_deg": float(args.half_angle_deg),
        "bands": int(args.bands),
        "seed": int(args.seed),
        "severity_weights": {
            "mild": float(severity_weights[0]),
            "medium": float(severity_weights[1]),
            "strong": float(severity_weights[2]),
        },
        "neutral_eps": float(args.neutral_eps),
        "radial_blur_sigma": float(args.radial_blur_sigma),
        "gain_display_range": [float(args.gain_vmin), float(args.gain_vmax)],
        "examples": manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone. Wrote {len(schedule)} maps to: {maps_dir}")


if __name__ == "__main__":
    main()
