"""
Depth-dependent brightness and texture metrics for B-mode ultrasound.

The module focuses on robust depth-profile and texture statistics with explicit
exclusion of anechoic/dark regions (for example carotid lumen or acoustic
shadow) to reduce bias in TGC-oriented metrics.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import cv2
import numpy as np
import pandas as pd
from scipy import linalg, stats
from scipy.stats import wasserstein_distance
from skimage import measure, morphology
from skimage.filters import threshold_otsu, threshold_sauvola

try:
    # Newer skimage spelling
    from skimage.feature import graycomatrix, graycoprops
except ImportError:  # pragma: no cover - fallback for older versions
    from skimage.feature import greycomatrix as graycomatrix
    from skimage.feature import greycoprops as graycoprops


EPS = 1e-8
LOG_EPS = 1e-6

REQUIRED_CSV_COLUMNS = [
    "frame_index",
    "U_cov",
    "U_skew",
    "log_slope",
    "U_low",
    "enl_mean",
    "enl_std",
    "glcm_contrast_mean",
    "glcm_contrast_std",
    "glcm_homogeneity_mean",
    "glcm_homogeneity_std",
    "glcm_energy_mean",
    "glcm_energy_std",
    "glcm_entropy_mean",
    "glcm_entropy_std",
    "niqe",
    "brisque",
    "tenengrad_mean",
    "gradient_energy_mean",
    "speckle_contrast_mean",
    "speckle_contrast_std",
    "dark_fraction",
    "ref_nmi",
    "ref_cwssim",
    "ref_hist_wasserstein_depth_mean",
    "ref_hist_wasserstein_depth_std",
]


@dataclass
class FrameOptions:
    dark_method: str = "otsu"
    dark_min_area: int = 50
    n_median_rows: int = 1
    n_bands: int = 8
    levels: int = 32
    band_height: int = 32
    hist_bins: int = 64
    depth_bins: int = 8
    compute_niqe: bool = False
    compute_brisque: bool = False
    cwssim_window_size: int = 7
    cwssim_scales: int = 3
    cwssim_base_sigma: float = 1.2
    cwssim_k: float = 1e-6


def _normalize_gray(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] in (3, 4):
            conv = cv2.COLOR_BGR2GRAY if arr.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
            arr = cv2.cvtColor(arr, conv)
        else:
            arr = np.mean(arr, axis=2)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale frame, got shape={arr.shape}")

    if arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
    elif arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
    else:
        out = arr.astype(np.float32)
        max_val = float(np.nanmax(out)) if out.size else 0.0
        min_val = float(np.nanmin(out)) if out.size else 0.0
        if max_val > 1.0 or min_val < 0.0:
            if max_val <= 255.0 and min_val >= 0.0:
                out = out / 255.0
            else:
                den = max(max_val - min_val, EPS)
                out = (out - min_val) / den

    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _largest_component_bbox(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    labels = measure.label(mask.astype(bool), connectivity=2)
    if labels.max() == 0:
        return None
    regions = measure.regionprops(labels)
    if not regions:
        return None
    largest = max(regions, key=lambda r: r.area)
    return tuple(largest.bbox)


def _top_region_labels(labels: np.ndarray, limit: int = 2) -> list[int]:
    if labels.max() == 0:
        return []
    regions = sorted(measure.regionprops(labels), key=lambda reg: reg.area, reverse=True)
    return [reg.label for reg in regions[:limit]]


def _mask_valid_fraction(valid_mask: np.ndarray) -> float:
    if valid_mask.size == 0:
        return 0.0
    return float(valid_mask.mean())


def _nanmean(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _nanstd(x: np.ndarray) -> float:
    return float(np.nanstd(x)) if np.isfinite(x).any() else float("nan")


def _valid_mask_from_dark(img: np.ndarray, dark_mask: np.ndarray | None) -> np.ndarray:
    """
    Build the pixel-validity mask used by most metric families.

    Convention: True means "usable pixel", False means excluded (dark/anechoic).
    """
    if dark_mask is None:
        return np.ones_like(img, dtype=bool)
    dm = dark_mask.astype(bool)
    if dm.shape != img.shape:
        raise ValueError("dark_mask shape must match frame shape")
    return ~dm


def _masked_mean(arr: np.ndarray, mask: np.ndarray) -> float:
    vals = arr[mask]
    return float(np.mean(vals)) if vals.size > 0 else float("nan")


def _masked_std(arr: np.ndarray, mask: np.ndarray) -> float:
    vals = arr[mask]
    return float(np.std(vals)) if vals.size > 0 else float("nan")


def _rolling_nanmedian(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    out = np.full_like(values, np.nan, dtype=np.float32)
    for i in range(values.shape[0]):
        w = padded[i : i + window]
        out[i] = np.nanmedian(w)
    return out


def _quantize(frame: np.ndarray, levels: int) -> np.ndarray:
    levels = max(2, int(levels))
    return np.clip(np.round(frame * (levels - 1)), 0, levels - 1).astype(np.uint8)


def _framed_hist(frame: np.ndarray, bins: int = 64) -> tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(frame.ravel(), bins=bins, range=(0.0, 1.0), density=True)
    hist = hist.astype(np.float64) + EPS
    hist = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) * 0.5
    return hist, centers


def _hist_wasserstein_from_values(vals_a: np.ndarray, vals_b: np.ndarray, bins: int = 64) -> float:
    a = np.asarray(vals_a, dtype=np.float64).ravel()
    b = np.asarray(vals_b, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 8 or b.size < 8:
        return float("nan")
    a = np.clip(a, 0.0, 1.0)
    b = np.clip(b, 0.0, 1.0)

    bins = max(8, int(bins))
    counts_a, edges = np.histogram(a, bins=bins, range=(0.0, 1.0), density=False)
    counts_b, _ = np.histogram(b, bins=bins, range=(0.0, 1.0), density=False)
    pa = counts_a.astype(np.float64)
    pb = counts_b.astype(np.float64)
    pa = pa / (pa.sum() + EPS)
    pb = pb / (pb.sum() + EPS)
    centers = (edges[:-1] + edges[1:]) * 0.5
    return float(wasserstein_distance(centers, centers, pa, pb))


def _normalized_mutual_information_from_values(
    vals_a: np.ndarray, vals_b: np.ndarray, bins: int = 64
) -> float:
    a = np.asarray(vals_a, dtype=np.float64).ravel()
    b = np.asarray(vals_b, dtype=np.float64).ravel()
    good = np.isfinite(a) & np.isfinite(b)
    a = a[good]
    b = b[good]
    if a.size < 8 or b.size < 8:
        return float("nan")
    a = np.clip(a, 0.0, 1.0)
    b = np.clip(b, 0.0, 1.0)
    bins = max(8, int(bins))

    joint, _, _ = np.histogram2d(
        a,
        b,
        bins=bins,
        range=[[0.0, 1.0], [0.0, 1.0]],
        density=False,
    )
    pxy = joint.astype(np.float64)
    pxy = pxy / (pxy.sum() + EPS)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    pxpy = px @ py

    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log((pxy[nz] + EPS) / (pxpy[nz] + EPS))))

    hx = -float(np.sum(px[px > 0] * np.log(px[px > 0] + EPS)))
    hy = -float(np.sum(py[py > 0] * np.log(py[py > 0] + EPS)))
    denom = hx + hy
    if denom <= EPS:
        return 1.0
    return float(max(0.0, min(1.0, (2.0 * mi) / denom)))


def _depth_binned_hist_wasserstein(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    *,
    depth_bins: int = 8,
    hist_bins: int = 64,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    a = _normalize_gray(frame_a)
    b = _normalize_gray(frame_b)
    if a.shape != b.shape:
        a, b = _ensure_same_shape(a, b)
    h, _ = a.shape
    depth_bins = max(2, int(depth_bins))

    if valid_mask is None:
        valid = np.ones_like(a, dtype=bool)
    else:
        valid = valid_mask.astype(bool)
        if valid.shape != a.shape:
            raise ValueError("valid_mask shape must match frame shape")

    edges = np.linspace(0, h, num=depth_bins + 1, dtype=int)
    wd_vals: list[float] = []
    for bi in range(depth_bins):
        r0, r1 = int(edges[bi]), int(edges[bi + 1])
        if r1 <= r0:
            continue
        # Evaluate Wasserstein distance independently per depth interval.
        band_valid = valid[r0:r1, :]
        if np.count_nonzero(band_valid) < 16:
            continue
        wd = _hist_wasserstein_from_values(
            a[r0:r1, :][band_valid],
            b[r0:r1, :][band_valid],
            bins=hist_bins,
        )
        if math.isfinite(wd):
            wd_vals.append(float(wd))

    if not wd_vals:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "valid_bins": 0.0,
        }
    return {
        "mean": float(np.mean(wd_vals)),
        "std": float(np.std(wd_vals)),
        "valid_bins": float(len(wd_vals)),
    }


def _cwssim_approx(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    *,
    window_size: int = 7,
    scales: int = 3,
    base_sigma: float = 1.2,
    k: float = 1e-6,
    valid_mask: np.ndarray | None = None,
) -> float:
    a = _normalize_gray(frame_a).astype(np.float32, copy=False)
    b = _normalize_gray(frame_b).astype(np.float32, copy=False)
    if a.shape != b.shape:
        a, b = _ensure_same_shape(a, b)
    valid: np.ndarray | None = None
    if valid_mask is not None:
        valid = valid_mask.astype(bool)
        if valid.shape != a.shape:
            raise ValueError("valid_mask shape must match frame shape")

    ws = max(1, int(window_size))
    if ws % 2 == 0:
        ws += 1
    scales = max(1, int(scales))
    base_sigma = max(0.2, float(base_sigma))
    k = max(1e-12, float(k))

    scale_scores: list[float] = []
    for si in range(scales):
        sigma = base_sigma * (2.0 ** si)
        a_s = cv2.GaussianBlur(a, (0, 0), sigmaX=sigma, sigmaY=sigma)
        b_s = cv2.GaussianBlur(b, (0, 0), sigmaX=sigma, sigmaY=sigma)

        # Complex-valued filter bank approximation using Sobel quadrature pair.
        a_re = cv2.Sobel(a_s, cv2.CV_32F, 1, 0, ksize=3)
        a_im = cv2.Sobel(a_s, cv2.CV_32F, 0, 1, ksize=3)
        b_re = cv2.Sobel(b_s, cv2.CV_32F, 1, 0, ksize=3)
        b_im = cv2.Sobel(b_s, cv2.CV_32F, 0, 1, ksize=3)

        cross_re = a_re * b_re + a_im * b_im
        cross_im = a_im * b_re - a_re * b_im
        energy = (a_re * a_re + a_im * a_im) + (b_re * b_re + b_im * b_im)

        if ws > 1:
            cross_re = cv2.GaussianBlur(cross_re, (ws, ws), sigmaX=0.0, sigmaY=0.0)
            cross_im = cv2.GaussianBlur(cross_im, (ws, ws), sigmaX=0.0, sigmaY=0.0)
            energy = cv2.GaussianBlur(energy, (ws, ws), sigmaX=0.0, sigmaY=0.0)

        num = 2.0 * np.sqrt(cross_re * cross_re + cross_im * cross_im) + k
        den = energy + k
        cw_map = num / np.clip(den, k, None)

        if valid is not None:
            vals = cw_map[valid]
            if vals.size == 0:
                continue
            scale_scores.append(float(np.mean(vals)))
        else:
            scale_scores.append(float(np.mean(cw_map)))

    if not scale_scores:
        return float("nan")
    return float(np.mean(scale_scores))


def _frechet_distance(mu1: np.ndarray, c1: np.ndarray, mu2: np.ndarray, c2: np.ndarray) -> float:
    diff = mu1 - mu2
    cov_prod = c1 @ c2
    sqrt_cov_prod, _ = linalg.sqrtm(cov_prod, disp=False)
    if np.iscomplexobj(sqrt_cov_prod):
        sqrt_cov_prod = np.real(sqrt_cov_prod)
    fid = diff.dot(diff) + np.trace(c1 + c2 - 2.0 * sqrt_cov_prod)
    return float(np.real(fid))


def _polynomial_mmd2_unbiased(
    feats_a: np.ndarray,
    feats_b: np.ndarray,
    *,
    degree: int = 3,
    gamma: float | None = None,
    coef0: float = 1.0,
) -> float:
    """
    Unbiased MMD^2 estimate with a polynomial kernel.
    Used as a lightweight KID implementation on extracted feature vectors.
    """
    x = np.asarray(feats_a, dtype=np.float64)
    y = np.asarray(feats_b, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        return float("nan")

    m, n = x.shape[0], y.shape[0]
    if m < 2 or n < 2:
        return float("nan")

    d = x.shape[1]
    gamma_val = (1.0 / max(1, d)) if gamma is None else float(gamma)
    degree = max(1, int(degree))
    coef0 = float(coef0)

    k_xx = np.power(gamma_val * (x @ x.T) + coef0, degree).astype(np.float64, copy=False)
    k_yy = np.power(gamma_val * (y @ y.T) + coef0, degree).astype(np.float64, copy=False)
    k_xy = np.power(gamma_val * (x @ y.T) + coef0, degree).astype(np.float64, copy=False)

    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)

    term_xx = float(np.sum(k_xx) / (m * (m - 1)))
    term_yy = float(np.sum(k_yy) / (n * (n - 1)))
    term_xy = float(np.sum(k_xy) / (m * n))
    return float(term_xx + term_yy - 2.0 * term_xy)


def _simple_feature_embedding(frame: np.ndarray, hist_bins: int = 32) -> np.ndarray:
    hist, _ = np.histogram(frame.ravel(), bins=hist_bins, range=(0.0, 1.0), density=True)
    hist = hist.astype(np.float32)
    hist = hist / (np.sum(hist) + EPS)
    grads_x = cv2.Sobel(frame, cv2.CV_32F, 1, 0, ksize=3)
    grads_y = cv2.Sobel(frame, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grads_x * grads_x + grads_y * grads_y)
    stats_vec = np.array(
        [
            float(np.mean(frame)),
            float(np.std(frame)),
            float(stats.skew(frame.ravel(), bias=False)) if frame.size > 8 else 0.0,
            float(stats.kurtosis(frame.ravel(), fisher=True, bias=False)) if frame.size > 8 else 0.0,
            float(np.mean(grad_mag)),
            float(np.std(grad_mag)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([hist, stats_vec], axis=0)


def _ensure_same_shape(frame_a: np.ndarray, frame_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if frame_a.shape == frame_b.shape:
        return frame_a, frame_b
    h, w = frame_a.shape
    resized = cv2.resize(frame_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return frame_a, resized


def _ordered_scalar_columns(df: pd.DataFrame) -> list[str]:
    numeric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    ordered = [col for col in REQUIRED_CSV_COLUMNS if col in numeric_cols]
    extras = [col for col in numeric_cols if col not in ordered]
    return ordered + extras


def _empty_metrics_dataframe() -> pd.DataFrame:
    return pd.DataFrame(columns=REQUIRED_CSV_COLUMNS)


def _ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the canonical scalar schema exists so CSV/export is stable.
    """
    for col in REQUIRED_CSV_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df


def _compute_opencv_quality_score(
    img: np.ndarray,
    *,
    compute: bool,
    quality_attr: str,
) -> tuple[float, bool]:
    """
    Run an OpenCV quality metric if requested and available.
    """
    if not compute or not hasattr(cv2, "quality"):
        return float("nan"), False
    fn = getattr(cv2.quality, quality_attr, None)
    if fn is None:
        return float("nan"), False

    try:
        # OpenCV quality APIs consume uint8 grayscale images.
        out = fn((img * 255.0).astype(np.uint8))
        return float(np.asarray(out).reshape(-1)[0]), True
    except Exception:
        return float("nan"), True


def _extract_fid_features_with_pytorch_fid(frames: list[np.ndarray]) -> np.ndarray:
    import torch
    import torch.nn.functional as torch_f
    from pytorch_fid.inception import InceptionV3

    if not frames:
        return np.zeros((0, 2048), dtype=np.float32)

    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    model = InceptionV3([block_idx]).eval()

    tensors = []
    for frame in frames:
        resized = cv2.resize(frame, (299, 299), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).float().unsqueeze(0).repeat(3, 1, 1)
        tensors.append(tensor)

    batch = torch.stack(tensors, dim=0)
    with torch.no_grad():
        pred = model(batch)[0]
        if pred.shape[-2:] != (1, 1):
            pred = torch_f.adaptive_avg_pool2d(pred, output_size=(1, 1))
        pred = pred.squeeze(-1).squeeze(-1)

    return pred.cpu().numpy().astype(np.float64)


def _feature_matrix_from_extractor(
    frames: list[np.ndarray],
    extractor: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    feats = np.asarray([extractor(f) for f in frames], dtype=np.float64)
    if feats.ndim == 1:
        feats = feats.reshape(1, -1)
    return feats


def _extract_distribution_feature_pair(
    gen_frames: list[np.ndarray],
    ref_frames: list[np.ndarray],
    *,
    compute_fid: bool,
    compute_kid: bool,
    feature_extractor: Optional[Callable[[np.ndarray], np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Select a feature backend for distribution metrics with deterministic fallback.
    """
    if feature_extractor is not None:
        return (
            _feature_matrix_from_extractor(gen_frames, feature_extractor),
            _feature_matrix_from_extractor(ref_frames, feature_extractor),
            "custom_extractor",
        )

    if compute_fid or compute_kid:
        try:
            return (
                _extract_fid_features_with_pytorch_fid(gen_frames),
                _extract_fid_features_with_pytorch_fid(ref_frames),
                "pytorch_fid",
            )
        except Exception:
            pass

    return (
        _feature_matrix_from_extractor(gen_frames, _simple_feature_embedding),
        _feature_matrix_from_extractor(ref_frames, _simple_feature_embedding),
        "simple_embedding",
    )


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Normalize a single frame to float32 [0,1] and trim black margins.

    The returned frame may be cropped to the dominant imaging ROI, so paired
    reference frames are resized to match when reference statistics are
    computed.
    """
    img = _normalize_gray(frame)
    src_area = img.shape[0] * img.shape[1]

    positive = img[img > 0]
    if positive.size > 0:
        p90 = float(np.percentile(positive, 90))
        thr = max(1e-3, 0.02 * p90)
    else:
        thr = 0.0

    fg = img > thr if thr > 0.0 else (img > 0.0)
    if not np.any(fg):
        return img

    fg = morphology.binary_closing(fg, morphology.disk(3))
    fg = morphology.remove_small_objects(fg, min_size=128)
    if not np.any(fg):
        fg = img > 0.0
        if not np.any(fg):
            return img

    bbox = _largest_component_bbox(fg)
    if bbox is None:
        return img

    min_r, min_c, max_r, max_c = bbox
    cropped = img[min_r:max_r, min_c:max_c]
    crop_area = cropped.shape[0] * cropped.shape[1]
    if crop_area <= 0 or crop_area < 0.10 * src_area:
        return img
    return cropped.astype(np.float32, copy=False)


def detect_dark_regions(frame: np.ndarray, method: str = "otsu", min_area_px: int = 50) -> np.ndarray:
    """
    Detect dark or anechoic regions. Output is bool mask with True for dark pixels.

    The heuristics are carotid-oriented:
    - central lumen: centroid in the central 60 percent width and top 70
      percent height
    - deep shadow: vertically elongated component whose lower edge reaches the
      lower half of the image
    If neither heuristic matches, the two largest dark components are retained.
    """
    img = _normalize_gray(frame)
    h, w = img.shape

    smooth = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0, sigmaY=1.0)
    method_l = method.lower().strip()

    if method_l == "sauvola":
        win = min(min(h, w) // 2 * 2 - 1, 31)
        win = max(win, 15)
        if win % 2 == 0:
            win += 1
        local_thr = threshold_sauvola(smooth, window_size=win)
        dark = smooth <= local_thr
    else:
        try:
            thr = float(threshold_otsu(smooth))
        except ValueError:
            thr = float(np.median(smooth))
        dark = smooth <= thr

    selem = morphology.disk(2)
    dark = morphology.binary_closing(dark, selem)
    dark = morphology.binary_opening(dark, selem)
    dark = morphology.remove_small_objects(dark, min_size=max(1, int(min_area_px)))

    labels = measure.label(dark.astype(bool), connectivity=2)
    if labels.max() == 0:
        return np.zeros_like(img, dtype=bool)

    keep_labels: list[int] = []
    for reg in measure.regionprops(labels):
        if reg.area < min_area_px:
            continue
        cy, cx = reg.centroid
        min_r, min_c, max_r, max_c = reg.bbox
        rh = max_r - min_r
        rw = max_c - min_c
        central_lumen = (0.2 * w <= cx <= 0.8 * w) and (cy <= 0.7 * h)
        deep_shadow = (rh >= max(12, int(1.25 * max(rw, 1)))) and (max_r >= 0.5 * h)
        if central_lumen or deep_shadow:
            keep_labels.append(reg.label)

    if not keep_labels:
        keep_labels = _top_region_labels(labels, limit=2)

    keep_mask = np.isin(labels, keep_labels)
    return keep_mask.astype(bool)


def depth_profile_metrics(
    frame: np.ndarray, dark_mask: np.ndarray | None = None, n_median_rows: int = 1
) -> dict:
    """
    Depth-profile metrics based on robust row medians with optional dark exclusion.
    """
    img = _normalize_gray(frame)
    h, w = img.shape
    valid = _valid_mask_from_dark(img, dark_mask)

    row_medians = np.full(h, np.nan, dtype=np.float32)
    min_valid = max(1, int(0.25 * w))
    # Robust per-row profile: use median intensity over non-dark pixels.
    for r in range(h):
        vals = img[r, valid[r]]
        if vals.size >= min_valid:
            row_medians[r] = float(np.median(vals))

    k = max(1, int(n_median_rows))
    if k % 2 == 0:
        k += 1
    row_profile = _rolling_nanmedian(row_medians, k).astype(np.float32)
    finite = np.isfinite(row_profile)

    if finite.sum() < 3:
        return {
            "row_medians": row_profile,
            "U_cov": float("nan"),
            "U_skew": float("nan"),
            "log_slope": float("nan"),
            "U_low": float("nan"),
            "valid_row_fraction": float(finite.mean()),
        }

    prof = row_profile[finite].astype(np.float64)
    mean_prof = float(np.mean(prof))
    std_prof = float(np.std(prof))
    u_cov = 100.0 * std_prof / (mean_prof + EPS)
    if prof.size > 2:
        u_skew = 0.0 if std_prof < 1e-12 else float(stats.skew(prof, bias=False))
    else:
        u_skew = float("nan")

    x = np.arange(h, dtype=np.float64)[finite]
    y = np.log(np.clip(row_profile[finite].astype(np.float64), 0.0, 1.0) + LOG_EPS)
    slope = float(np.polyfit(x, y, 1)[0]) if x.size >= 2 else float("nan")

    tail = max(1, int(round(0.1 * h)))
    tail_values = row_profile[-tail:]
    finite_tail = np.isfinite(tail_values)
    finite_all = np.isfinite(row_profile)
    if not finite_tail.any() or not finite_all.any():
        u_low = float("nan")
    else:
        bottom10 = float(np.median(tail_values[finite_tail]))
        global_med = float(np.median(row_profile[finite_all]))
        u_low = float((global_med - bottom10) / (global_med + EPS) * 100.0)

    return {
        "row_medians": row_profile,
        "U_cov": float(u_cov),
        "U_skew": float(u_skew),
        "log_slope": float(slope),
        "U_low": float(u_low),
        "valid_row_fraction": float(finite.mean()),
    }


def glcm_band_metrics(
    frame: np.ndarray, dark_mask: np.ndarray | None = None, n_bands: int = 8, levels: int = 32
) -> dict:
    """
    GLCM texture metrics over horizontal depth bands, excluding dark regions.
    """
    img = _normalize_gray(frame)
    h, _ = img.shape
    levels = max(2, int(levels))
    n_bands = max(1, int(n_bands))
    q = _quantize(img, levels=levels)
    valid = _valid_mask_from_dark(img, dark_mask)

    band_edges = np.linspace(0, h, num=n_bands + 1, dtype=int)
    contrast_vals: list[float] = []
    homogeneity_vals: list[float] = []
    energy_vals: list[float] = []
    entropy_vals: list[float] = []
    valid_bands = 0

    angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]

    def append_nan_band_metrics() -> None:
        contrast_vals.append(float("nan"))
        homogeneity_vals.append(float("nan"))
        energy_vals.append(float("nan"))
        entropy_vals.append(float("nan"))

    for bi in range(n_bands):
        r0, r1 = int(band_edges[bi]), int(band_edges[bi + 1])
        if r1 <= r0:
            append_nan_band_metrics()
            continue

        band = q[r0:r1, :]
        band_valid = valid[r0:r1, :]
        if _mask_valid_fraction(band_valid) < 0.5:
            append_nan_band_metrics()
            continue

        if np.count_nonzero(band_valid) < 4:
            append_nan_band_metrics()
            continue

        valid_bands += 1
        band_fill = band.copy()
        fill_val = int(np.median(band[band_valid])) if np.count_nonzero(band_valid) else 0
        band_fill[~band_valid] = fill_val

        glcm = graycomatrix(
            band_fill,
            distances=[1],
            angles=angles,
            levels=levels,
            symmetric=True,
            normed=True,
        )
        contrast_vals.append(float(graycoprops(glcm, "contrast").mean()))
        homogeneity_vals.append(float(graycoprops(glcm, "homogeneity").mean()))
        energy_vals.append(float(graycoprops(glcm, "energy").mean()))
        entropy_vals.append(float(-np.sum(glcm * np.log2(glcm + EPS))))

    contrast_arr = np.asarray(contrast_vals, dtype=np.float32)
    homogeneity_arr = np.asarray(homogeneity_vals, dtype=np.float32)
    energy_arr = np.asarray(energy_vals, dtype=np.float32)
    entropy_arr = np.asarray(entropy_vals, dtype=np.float32)
    contrast_std = _nanstd(contrast_arr)
    homogeneity_std = _nanstd(homogeneity_arr)
    energy_std = _nanstd(energy_arr)
    entropy_std = _nanstd(entropy_arr)

    return {
        "glcm_contrast_per_band": contrast_arr,
        "glcm_homogeneity_per_band": homogeneity_arr,
        "glcm_energy_per_band": energy_arr,
        "glcm_entropy_per_band": entropy_arr,
        "glcm_contrast_mean": _nanmean(contrast_arr),
        "glcm_contrast_std": contrast_std,
        "glcm_contrast_band_variation": contrast_std,
        "glcm_homogeneity_mean": _nanmean(homogeneity_arr),
        "glcm_homogeneity_std": homogeneity_std,
        "glcm_homogeneity_band_variation": homogeneity_std,
        "glcm_energy_mean": _nanmean(energy_arr),
        "glcm_energy_std": energy_std,
        "glcm_energy_band_variation": energy_std,
        "glcm_entropy_mean": _nanmean(entropy_arr),
        "glcm_entropy_std": entropy_std,
        "glcm_entropy_band_variation": entropy_std,
        "glcm_valid_band_fraction": float(valid_bands / float(n_bands)),
        "glcm_band_edges": band_edges.astype(np.int32),
    }


def enl_per_band(frame: np.ndarray, dark_mask: np.ndarray | None = None, band_height: int = 32) -> dict:
    """
    Equivalent Number of Looks (ENL) over horizontal bands.
    """
    img = _normalize_gray(frame)
    h, _ = img.shape
    bh = max(1, int(band_height))
    valid = _valid_mask_from_dark(img, dark_mask)

    enl_vals: list[float] = []
    band_count = 0
    valid_bands = 0
    for r0 in range(0, h, bh):
        band_count += 1
        r1 = min(h, r0 + bh)
        band = img[r0:r1, :]
        band_valid = valid[r0:r1, :]
        if _mask_valid_fraction(band_valid) < 0.5 or np.count_nonzero(band_valid) < 4:
            enl_vals.append(float("nan"))
            continue
        valid_bands += 1
        vals = band[band_valid]
        mean_v = float(np.mean(vals))
        var_v = float(np.var(vals))
        enl = (mean_v * mean_v) / (var_v + EPS)
        enl_vals.append(float(enl))

    enl_arr = np.asarray(enl_vals, dtype=np.float32)
    return {
        "enl_per_band": enl_arr,
        "enl_mean": _nanmean(enl_arr),
        "enl_std": _nanstd(enl_arr),
        "enl_valid_band_fraction": float(valid_bands / float(max(1, band_count))),
    }


def no_reference_metrics(
    frame: np.ndarray,
    dark_mask: np.ndarray | None = None,
    compute_niqe: bool = True,
    compute_brisque: bool = False,
) -> dict:
    """
    No-reference quality metrics with graceful fallback when NIQE/BRISQUE are unavailable.
    """
    img = _normalize_gray(frame)
    valid = _valid_mask_from_dark(img, dark_mask)

    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy
    tenengrad = np.sqrt(grad_sq)
    gradient_energy = grad_sq
    contrast_std = _masked_std(img, valid)

    local_mean = cv2.blur(img, (7, 7))
    local_sq_mean = cv2.blur(img * img, (7, 7))
    local_var = np.clip(local_sq_mean - local_mean * local_mean, 0.0, None)
    local_std = np.sqrt(local_var)
    speckle_contrast = local_std / (local_mean + EPS)

    niqe_score, niqe_available = _compute_opencv_quality_score(
        img,
        compute=compute_niqe,
        quality_attr="QualityNIQE_compute",
    )
    brisque_score, brisque_available = _compute_opencv_quality_score(
        img,
        compute=compute_brisque,
        quality_attr="QualityBRISQUE_compute",
    )

    return {
        "niqe": float(niqe_score),
        "brisque": float(brisque_score),
        "niqe_requested": bool(compute_niqe),
        "brisque_requested": bool(compute_brisque),
        "niqe_available": bool(niqe_available),
        "brisque_available": bool(brisque_available),
        "tenengrad_mean": _masked_mean(tenengrad, valid),
        "gradient_energy_mean": _masked_mean(gradient_energy, valid),
        "global_contrast_std": contrast_std,
        "speckle_contrast_mean": _masked_mean(speckle_contrast, valid),
        "speckle_contrast_std": _masked_std(speckle_contrast, valid),
    }


def distribution_metrics(
    generated_frames: list[np.ndarray],
    ref_frames: list[np.ndarray] | None,
    compute_fid: bool = True,
    compute_kid: bool = False,
    feature_extractor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> dict:
    """
    Distribution-level metrics with optional Inception-feature FID/KID support.
    """
    gen = [preprocess_frame(f) for f in generated_frames]
    out: dict[str, Any] = {}

    if ref_frames is not None and len(ref_frames) > 0:
        ref = [preprocess_frame(f) for f in ref_frames]
        gen_feat, ref_feat, feature_source = _extract_distribution_feature_pair(
            gen,
            ref,
            compute_fid=compute_fid,
            compute_kid=compute_kid,
            feature_extractor=feature_extractor,
        )

        mu_g = np.mean(gen_feat, axis=0)
        mu_r = np.mean(ref_feat, axis=0)
        cov_g = np.cov(gen_feat, rowvar=False) if gen_feat.shape[0] > 1 else np.eye(gen_feat.shape[1]) * EPS
        cov_r = np.cov(ref_feat, rowvar=False) if ref_feat.shape[0] > 1 else np.eye(ref_feat.shape[1]) * EPS
        fid_like = _frechet_distance(mu_g, cov_g, mu_r, cov_r)
        kid_score = _polynomial_mmd2_unbiased(gen_feat, ref_feat) if compute_kid else float("nan")

        out.update(
            {
                "feature_source": feature_source,
                "fid": float(fid_like),
                "frechet_distance": float(fid_like),
                "gen_feature_mean_norm": float(np.linalg.norm(mu_g)),
                "ref_feature_mean_norm": float(np.linalg.norm(mu_r)),
                "gen_feature_cov_trace": float(np.trace(cov_g)),
                "ref_feature_cov_trace": float(np.trace(cov_r)),
            }
        )
        if compute_kid and math.isfinite(kid_score):
            out["kid"] = float(kid_score)
        return out

    # No reference provided: compare top-half and bottom-half histograms across set.
    kl_tb_list: list[float] = []
    kl_bt_list: list[float] = []
    js_list: list[float] = []
    wd_list: list[float] = []

    for f in gen:
        h, _ = f.shape
        split = max(1, h // 2)
        top = f[:split, :]
        bottom = f[split:, :] if split < h else f[:split, :]
        p, centers = _framed_hist(top, bins=64)
        q, _ = _framed_hist(bottom, bins=64)
        kl_tb = float(np.sum(p * np.log((p + EPS) / (q + EPS))))
        kl_bt = float(np.sum(q * np.log((q + EPS) / (p + EPS))))
        m = 0.5 * (p + q)
        js = 0.5 * np.sum(p * np.log((p + EPS) / (m + EPS))) + 0.5 * np.sum(q * np.log((q + EPS) / (m + EPS)))
        wd = float(wasserstein_distance(centers, centers, p, q))
        kl_tb_list.append(kl_tb)
        kl_bt_list.append(kl_bt)
        js_list.append(float(js))
        wd_list.append(wd)

    out.update(
        {
            "feature_source": "top_bottom_hist",
            "kl_top_bottom_mean": float(np.mean(kl_tb_list)) if kl_tb_list else float("nan"),
            "kl_bottom_top_mean": float(np.mean(kl_bt_list)) if kl_bt_list else float("nan"),
            "js_top_bottom_mean": float(np.mean(js_list)) if js_list else float("nan"),
            "wasserstein_top_bottom_mean": float(np.mean(wd_list)) if wd_list else float("nan"),
            "js_top_bottom_std": float(np.std(js_list)) if js_list else float("nan"),
        }
    )
    return out


def temporal_stability_metric(frames: list[np.ndarray], use_lpips: bool = False) -> dict:
    """
    Frame-to-frame stability via profile difference and absolute-difference flicker.
    """
    if len(frames) < 2:
        return {
            "temporal_profile_l1_mean": float("nan"),
            "temporal_profile_l1_std": float("nan"),
            "temporal_mad_mean": float("nan"),
            "temporal_mad_std": float("nan"),
            "lpips_mean": float("nan"),
            "lpips_std": float("nan"),
            "lpips_available": False,
            "frame_pairs_evaluated": 0,
        }

    proc = [_normalize_gray(f) for f in frames]
    base_shape = proc[0].shape
    proc = [p if p.shape == base_shape else cv2.resize(p, (base_shape[1], base_shape[0]), interpolation=cv2.INTER_LINEAR) for p in proc]

    profile_diffs: list[float] = []
    mad_diffs: list[float] = []
    pair_count = 0

    prev_frame = proc[0]
    prev_prof = depth_profile_metrics(prev_frame, detect_dark_regions(prev_frame))["row_medians"]
    for cur in proc[1:]:
        try:
            cur_prof = depth_profile_metrics(cur, detect_dark_regions(cur))["row_medians"]
            profile_diffs.append(float(np.nanmean(np.abs(cur_prof - prev_prof))))
            mad_diffs.append(float(np.mean(np.abs(cur - prev_frame))))
            pair_count += 1
            prev_prof = cur_prof
        except Exception:
            pass
        prev_frame = cur

    lpips_scores: list[float] = []
    lpips_available = False
    if use_lpips:
        try:
            import torch
            import lpips

            metric = lpips.LPIPS(net="alex")
            metric.eval()
            lpips_available = True
            for a, b in zip(proc[:-1], proc[1:]):
                try:
                    aa = torch.from_numpy(a).float().unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
                    bb = torch.from_numpy(b).float().unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
                    aa = aa * 2.0 - 1.0
                    bb = bb * 2.0 - 1.0
                    with torch.no_grad():
                        score = metric(aa, bb).item()
                    lpips_scores.append(float(score))
                except Exception:
                    continue
        except Exception:
            lpips_available = False
            lpips_scores = []

    return {
        "temporal_profile_l1_mean": float(np.mean(profile_diffs)) if profile_diffs else float("nan"),
        "temporal_profile_l1_std": float(np.std(profile_diffs)) if profile_diffs else float("nan"),
        "temporal_mad_mean": float(np.mean(mad_diffs)) if mad_diffs else float("nan"),
        "temporal_mad_std": float(np.std(mad_diffs)) if mad_diffs else float("nan"),
        "lpips_mean": float(np.mean(lpips_scores)) if lpips_scores else float("nan"),
        "lpips_std": float(np.std(lpips_scores)) if lpips_scores else float("nan"),
        "lpips_available": bool(lpips_available),
        "frame_pairs_evaluated": int(pair_count),
    }


def evaluate_frame_with_options(
    frame: np.ndarray,
    ref_frame: np.ndarray | None = None,
    *,
    dark_method: str = "otsu",
    dark_min_area: int = 50,
    n_median_rows: int = 1,
    n_bands: int = 8,
    levels: int = 32,
    band_height: int = 32,
    hist_bins: int = 64,
    depth_bins: int = 8,
    compute_niqe: bool = True,
    compute_brisque: bool = False,
    cwssim_window_size: int = 7,
    cwssim_scales: int = 3,
    cwssim_base_sigma: float = 1.2,
    cwssim_k: float = 1e-6,
) -> dict:
    """
    Extended frame evaluation with explicit options (used by CLI/train integration).
    """
    # Stage 1: preprocess + dark mask once, then reuse across all metric families.
    img = preprocess_frame(frame)
    dark = detect_dark_regions(img, method=dark_method, min_area_px=dark_min_area)

    depth = depth_profile_metrics(img, dark_mask=dark, n_median_rows=n_median_rows)
    glcm = glcm_band_metrics(img, dark_mask=dark, n_bands=n_bands, levels=levels)
    enl = enl_per_band(img, dark_mask=dark, band_height=band_height)
    nr = no_reference_metrics(img, dark_mask=dark, compute_niqe=compute_niqe, compute_brisque=compute_brisque)

    out: dict[str, Any] = {
        "dark_fraction": float(np.mean(dark)),
        "frame_height": int(img.shape[0]),
        "frame_width": int(img.shape[1]),
    }
    out.update(depth)
    out.update(glcm)
    out.update(enl)
    out.update(nr)

    if ref_frame is not None:
        # Stage 2 (optional): pairwise metrics against a matched reference frame.
        ref = preprocess_frame(ref_frame)
        img_r, ref_r = _ensure_same_shape(img, ref)
        out["ref_l1"] = float(np.mean(np.abs(img_r - ref_r)))
        hb = max(8, int(hist_bins))
        p, bins = _framed_hist(img_r, bins=hb)
        q, _ = _framed_hist(ref_r, bins=hb)
        out["ref_hist_wasserstein"] = float(wasserstein_distance(bins, bins, p, q))

        ref_dark = detect_dark_regions(ref_r, method=dark_method, min_area_px=dark_min_area)
        valid = (~dark.astype(bool)) & (~ref_dark.astype(bool))
        if np.count_nonzero(valid) < 16:
            valid = None

        if valid is None:
            vals_img = img_r.ravel()
            vals_ref = ref_r.ravel()
        else:
            vals_img = img_r[valid]
            vals_ref = ref_r[valid]

        out["ref_nmi"] = _normalized_mutual_information_from_values(vals_img, vals_ref, bins=hb)
        out["ref_cwssim"] = _cwssim_approx(
            img_r,
            ref_r,
            window_size=cwssim_window_size,
            scales=cwssim_scales,
            base_sigma=cwssim_base_sigma,
            k=cwssim_k,
            valid_mask=valid,
        )

        wd_depth = _depth_binned_hist_wasserstein(
            img_r,
            ref_r,
            depth_bins=depth_bins,
            hist_bins=hb,
            valid_mask=valid,
        )
        out["ref_hist_wasserstein_depth_mean"] = wd_depth["mean"]
        out["ref_hist_wasserstein_depth_std"] = wd_depth["std"]

    return out


def evaluate_frame(frame: np.ndarray, ref_frame: np.ndarray = None) -> dict:
    """
    Compute depth profile, GLCM, ENL, and no-reference metrics for one frame.
    """
    return evaluate_frame_with_options(frame, ref_frame=ref_frame)


def _evaluate_clip_with_options(
    frames: Iterator[np.ndarray],
    reference_frames: Optional[Iterator[np.ndarray]] = None,
    options: Optional[FrameOptions] = None,
) -> pd.DataFrame:
    opts = options or FrameOptions()
    option_kwargs = asdict(opts)
    rows: list[dict[str, Any]] = []
    ref_iter = iter(reference_frames) if reference_frames is not None else None

    for idx, frame in enumerate(frames):
        ref_frame = None
        if ref_iter is not None:
            try:
                ref_frame = next(ref_iter)
            except StopIteration:
                ref_frame = None

        metrics = evaluate_frame_with_options(
            frame,
            ref_frame=ref_frame,
            **option_kwargs,
        )
        metrics["frame_index"] = int(idx)
        rows.append(metrics)

    if not rows:
        return _empty_metrics_dataframe()

    df = pd.DataFrame(rows)
    return _ensure_required_columns(df)


def evaluate_clip(
    frames: Iterator[np.ndarray], reference_frames: Optional[Iterator[np.ndarray]] = None
) -> pd.DataFrame:
    """
    Compute per-frame metrics and return as DataFrame using default options.
    """
    return _evaluate_clip_with_options(frames, reference_frames=reference_frames, options=FrameOptions())


def aggregate_clip_metrics(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """
    Aggregate numeric per-frame metrics using mean / median / std.
    """
    if df.empty:
        return {"mean": {}, "median": {}, "std": {}}

    numeric_cols = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)

    num = df[numeric_cols]
    mean_d = {k: float(v) for k, v in num.mean(numeric_only=True).to_dict().items()}
    med_d = {k: float(v) for k, v in num.median(numeric_only=True).to_dict().items()}
    std_d = {k: float(v) for k, v in num.std(numeric_only=True).to_dict().items()}
    return {"mean": mean_d, "median": med_d, "std": std_d}


def aggregate_per_band_arrays(df: pd.DataFrame) -> dict[str, list[float]]:
    """
    Aggregate array-valued per-band columns using NaN-aware mean across frames.
    """
    out: dict[str, list[float]] = {}
    for col in df.columns:
        values = [v for v in df[col].tolist() if isinstance(v, np.ndarray)]
        if not values:
            continue
        max_len = max(v.shape[0] for v in values if v.ndim == 1)
        if max_len <= 0:
            continue
        stack = np.full((len(values), max_len), np.nan, dtype=np.float64)
        for i, arr in enumerate(values):
            if arr.ndim != 1:
                continue
            n = min(max_len, arr.shape[0])
            stack[i, :n] = arr[:n]
        out[col] = np.nanmean(stack, axis=0).astype(np.float32).tolist()
    return out


def save_clip_outputs(
    df: pd.DataFrame,
    csv_path: str | Path,
    json_path: str | Path | None = None,
    *,
    source_meta: dict | None = None,
    generated_frames: list[np.ndarray] | None = None,
    reference_frames: list[np.ndarray] | None = None,
    compute_fid: bool = False,
    compute_kid: bool = False,
    use_lpips: bool = False,
) -> dict:
    """
    Save scalar CSV output and optional JSON summary for a clip evaluation.
    """
    out_df = _ensure_required_columns(df.copy())

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_df[_ordered_scalar_columns(out_df)].to_csv(csv_path, index=False)

    clip_meta = {"frame_count": int(len(out_df))}
    if source_meta:
        clip_meta.update(source_meta)

    dist = {}
    temporal = {}
    if generated_frames:
        dist = distribution_metrics(
            generated_frames,
            reference_frames,
            compute_fid=compute_fid,
            compute_kid=compute_kid,
        )
        temporal = temporal_stability_metric(generated_frames, use_lpips=use_lpips)

    aggs = aggregate_clip_metrics(out_df)
    summary = {
        "clip": clip_meta,
        "aggregate_mean": aggs["mean"],
        "aggregate_median": aggs["median"],
        "aggregate_std": aggs["std"],
        "per_band": aggregate_per_band_arrays(out_df),
        "distribution_metrics": dist,
        "temporal_stability": temporal,
    }
    jsonable = to_jsonable(summary)

    if json_path is not None:
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(jsonable, handle, indent=2)

    return jsonable


def to_jsonable(obj: Any) -> Any:
    """
    Convert nested objects containing numpy/pandas types into JSON-safe values.
    """
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


__all__ = [
    "FrameOptions",
    "REQUIRED_CSV_COLUMNS",
    "preprocess_frame",
    "detect_dark_regions",
    "depth_profile_metrics",
    "glcm_band_metrics",
    "enl_per_band",
    "no_reference_metrics",
    "distribution_metrics",
    "temporal_stability_metric",
    "evaluate_frame",
    "evaluate_frame_with_options",
    "evaluate_clip",
    "aggregate_clip_metrics",
    "aggregate_per_band_arrays",
    "save_clip_outputs",
    "to_jsonable",
]
