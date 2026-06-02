"""
Training script.

Key points:
- Uses WindowDataset. Only the **center** frame is degraded.
- We inject the degraded center into the clean window so the generator
  receives temporal context from neighbors and a *bad* center to fix.
- Losses bias the heads: reflectance→edges, illumination→smooth gain, etc.
"""

import itertools
import math
import os
import random
import csv
import json
import inspect
import time
import shutil
import subprocess
import sys
from collections import defaultdict
from copy import deepcopy

import torch.nn.functional as F
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
import numpy as np
from scipy.stats import wasserstein_distance
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

try:  # optional: statistical tests for experiment aggregation
    from scipy.stats import ttest_rel, wilcoxon
except Exception:  # pragma: no cover - SciPy subset install
    ttest_rel = None
    wilcoxon = None

from datasets.video_pairs import WindowDataset
from losses.losses import (
    PerceptualLoss,
    gradient_correlation_loss,
    histogram_loss,
    illumination_smoothness,
    lowrank_reg,
    lsgan_d_loss,
    lsgan_g_loss,
    patch_reconstruction_loss,
    robust_edge_consistency,
    sobel_xy,
    ssim_loss,
    temporal_smooth,
)
from models.discriminator import PatchDiscriminator
from models.generator import Generator, PhysicsGainGenerator
from models.geogain import GeoGainNet
from models.pix2pix import UNetGenerator as Pix2PixGenerator
from utils.plots import plot_training_curves, plot_test_evaluation_summary
from utils.anatomy_metrics import anatomy_focus_mask, anatomy_gradcorr, anatomy_nmi
from utils.gain_geometry import (
    build_curved_content_mask as build_curved_content_mask_shared,
    build_curved_depth_map as build_curved_depth_map_shared,
    compute_curved_geometry as compute_curved_geometry_shared,
    radial_profile_from_map as radial_profile_from_map_shared,
    reproject_radial_profile as reproject_radial_profile_shared,
    resolve_odd_kernel as resolve_odd_kernel_shared,
)

try:
    from tgc_metrics import (
        FrameOptions,
        _evaluate_clip_with_options,
        distribution_metrics as tgc_distribution_metrics,
        evaluate_clip,
        evaluate_frame_with_options as evaluate_tgc_frame_with_options,
        save_clip_outputs,
    )
except Exception:  # pragma: no cover - optional dependency path
    FrameOptions = None
    _evaluate_clip_with_options = None
    tgc_distribution_metrics = None
    evaluate_clip = None
    evaluate_tgc_frame_with_options = None
    save_clip_outputs = None

def set_seed(s):
    random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _build_aug_cfg(cfg):
    """
    Build augmentation config with conservative defaults.
    Keeps paired targets realistic unless user explicitly requests stronger ops.
    """
    data_cfg = cfg.get("data", {}) or {}
    raw_aug = data_cfg.get("augment")
    if raw_aug is None:
        # Backward compatibility: older configs keep augment at top-level.
        raw_aug = cfg.get("augment", {})

    aug_cfg = deepcopy(raw_aug or {})
    if not aug_cfg:
        return aug_cfg

    # Pair-preserving defaults: keep "good" target diagnostically plausible.
    aug_cfg.setdefault("preserve_paired_good", True)
    aug_cfg.setdefault("paired_gain_jitter", 0.03)
    aug_cfg.setdefault("paired_gamma_jitter", 0.03)
    aug_cfg.setdefault("paired_per_frame_gain_std", 0.0)
    aug_cfg.setdefault("paired_bad_gain_std", 0.0)
    aug_cfg.setdefault("disable_paired_photometric_if_gt", True)

    # Disable aggressive/randomized image corruption unless explicitly enabled.
    aug_cfg.setdefault("per_frame_gain_std", 0.0)
    aug_cfg.setdefault("gaussian_noise_std", 0.0)
    aug_cfg.setdefault("blur_prob", 0.0)
    aug_cfg.setdefault("cutout_prob", 0.0)
    aug_cfg.setdefault("temporal_jitter_prob", 0.0)
    aug_cfg.setdefault("mix_prob", 0.0)

    # Guard against accidentally inverted ranges.
    for lo_key, hi_key in (
        ("gain_min", "gain_max"),
        ("gamma_min", "gamma_max"),
        ("scale_min", "scale_max"),
    ):
        if lo_key in aug_cfg and hi_key in aug_cfg and aug_cfg[lo_key] > aug_cfg[hi_key]:
            aug_cfg[lo_key], aug_cfg[hi_key] = aug_cfg[hi_key], aug_cfg[lo_key]

    return aug_cfg


def _resolve_paired_neighbor_cfg(cfg, split_key):
    """
    Resolve paired-window neighbor source mode for a given split key ("train"|"val").
    """
    data_cfg = cfg.get("data", {}) or {}
    mode_key = f"{split_key}_paired_neighbor_mode"
    prob_key = f"{split_key}_paired_bad_neighbor_prob"
    mode = str(data_cfg.get(mode_key, data_cfg.get("paired_neighbor_mode", "good"))).strip().lower()
    if mode not in ("good", "bad", "mixed"):
        mode = "good"
    prob = float(data_cfg.get(prob_key, data_cfg.get("paired_bad_neighbor_prob", 0.0)))
    prob = float(min(1.0, max(0.0, prob)))
    return mode, prob


DEFAULT_PAIRED_QUALITY_METRIC_DIRECTION = {
    "PSNR": "higher",
    "SSIM": "higher",
    "L1": "lower",
    "GradCorr": "higher",
    "PatchL1": "lower",
    "Histogram": "higher",
    "MaskedL1": "lower",
    "MaskedSSIM": "higher",
    "AnatomyGradCorr_Target": "higher",
    "AnatomyNMI_Target": "higher",
    "HistWD": "lower",
    "HistWDDepth": "lower",
    "FID": "lower",
    "KID": "lower",
    "TGCProfileErr": "lower",
    "TGCProfileCorr": "higher",
    "TGCImprove": "higher",
    "GainGT_MAE": "lower",
    "GainGT_RMSE": "lower",
}


def _normalize_metric_direction(direction, default="higher"):
    d = str(direction).strip().lower()
    if d in ("higher", "high", "maximize", "max", "greater"):
        return "higher"
    if d in ("lower", "low", "minimize", "min", "smaller"):
        return "lower"
    return str(default).strip().lower()


def _resolve_paired_quality_metric_direction(cfg):
    resolved = dict(DEFAULT_PAIRED_QUALITY_METRIC_DIRECTION)
    cfg = cfg or {}
    train_cfg = cfg.get("train", {}) or {}
    for raw_map in (
        cfg.get("metric_direction"),
        train_cfg.get("metric_direction"),
        train_cfg.get("paired_quality_metric_direction"),
    ):
        if not isinstance(raw_map, dict):
            continue
        for raw_key, raw_dir in raw_map.items():
            key = str(raw_key).strip()
            if not key:
                continue
            resolved[key] = _normalize_metric_direction(raw_dir, default=resolved.get(key, "higher"))
    return resolved


def _metric_direction_sign(direction):
    return 1.0 if _normalize_metric_direction(direction) == "higher" else -1.0


def _signed_delta_from_values(bad_value, enhanced_value, direction):
    try:
        b = float(bad_value)
        e = float(enhanced_value)
    except Exception:
        return float("nan")
    if not (math.isfinite(b) and math.isfinite(e)):
        return float("nan")
    return _metric_direction_sign(direction) * (e - b)


def _signed_relative_symmetric_from_values(bad_value, enhanced_value, direction, eps=1e-6):
    """
    Symmetric signed relative improvement:
      s = +1 for higher-is-better metrics, s = -1 for lower-is-better metrics
      signed_rel = 2 * (s * (enhanced - bad)) / (abs(enhanced) + abs(bad) + eps)
    Positive values always indicate improvement.
    """
    try:
        b = float(bad_value)
        e = float(enhanced_value)
    except Exception:
        return float("nan")
    if not (math.isfinite(b) and math.isfinite(e)):
        return float("nan")
    den = abs(e) + abs(b) + float(max(eps, 1e-12))
    if not math.isfinite(den) or den <= 0.0:
        return float("nan")
    signed_num = _metric_direction_sign(direction) * (e - b)
    out = 2.0 * signed_num / den
    return float(out) if math.isfinite(out) else float("nan")


def _resolve_adv_weight(cfg, epoch):
    """
    Resolve adversarial weight with optional warmup + linear ramp.
    """
    train_cfg = cfg.get("train", {}) or {}
    adv_target = float(train_cfg.get("adv_weight", 0.0))
    if adv_target <= 0.0:
        return 0.0

    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    if epoch <= warmup_epochs:
        return 0.0

    ramp_epochs = int(train_cfg.get("adv_ramp_epochs", 0))
    if ramp_epochs <= 0:
        return adv_target

    progress = (float(epoch - warmup_epochs)) / max(1.0, float(ramp_epochs))
    progress = min(1.0, max(0.0, progress))
    return adv_target * progress

def save_sample_images(epoch, batch, pred, out_dir):
    """
    Save visual triplets: bad | predicted | good.
    batch: batch dict from validation
    pred: predicted tensor [1,1,H,W]
    """
    os.makedirs(out_dir, exist_ok=True)

    bad = batch["bad_center"][0]       # [1,H,W]
    good = batch["good_center"][0]
    pred = pred[0]

    grid = torch.cat([bad, pred, good], dim=-1)  # horizontal

    save_image(grid, os.path.join(out_dir, f"epoch_{epoch:03d}.png"))

def _ensure_4d(x):
    # x may be [B,1,H,W] or [B,H,W]
    if x.dim() == 4:
        return x
    if x.dim() == 3:
        # assume [B, H, W] -> add channel dim
        return x.unsqueeze(1)
    if x.dim() == 2:
        # assume single image [H,W] -> add batch and channel
        return x.unsqueeze(0).unsqueeze(0)
    raise RuntimeError(f"Unexpected tensor dims {x.dim()} for tensor with shape {tuple(x.shape)}")


def _normalized_depth_map(batch_size, height, width, device, dtype):
    depth = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype).view(
        1, 1, height, 1
    )
    return depth.expand(batch_size, 1, height, width)


def _use_depth_channel(cfg):
    model_cfg = (cfg or {}).get("model", {}) or {}
    if "use_depth_channel" in model_cfg:
        return bool(model_cfg.get("use_depth_channel"))
    return int(model_cfg.get("in_ch", 1)) > 1


def _resolve_model_input_channels(cfg):
    model_cfg = (cfg or {}).get("model", {}) or {}
    in_ch = int(model_cfg.get("in_ch", 1))
    if _use_depth_channel(cfg):
        in_ch = max(2, in_ch)
    return max(1, in_ch)


def _extract_pred_and_aux(out):
    """
    Normalize generator output across supported styles.
    Returns:
      pred: tensor [B,C,H,W] or [B,H,W]
      aux: dict (possibly empty)
    """
    aux = {}
    pred = None

    if isinstance(out, (tuple, list)):
        if len(out) == 0:
            raise RuntimeError("Generator returned an empty tuple/list.")
        pred = out[0]
        if len(out) >= 2 and isinstance(out[1], dict):
            aux = out[1]
    elif isinstance(out, dict):
        if "corrected" in out and torch.is_tensor(out["corrected"]):
            pred = out["corrected"]
        else:
            for v in out.values():
                if torch.is_tensor(v) and v.dim() >= 3:
                    pred = v
                    break
        aux = out
    elif torch.is_tensor(out):
        pred = out
    else:
        raise RuntimeError(f"Generator returned unexpected type: {type(out)}")

    if pred is None:
        raise RuntimeError("Could not extract prediction tensor from generator output.")
    return pred, aux


def _extract_apex_xy_from_batch(batch, device, dtype):
    apex = batch.get("degrade_gt_apex_xy")
    if not torch.is_tensor(apex):
        return None
    a = apex.to(device=device, dtype=dtype)
    if a.dim() == 1:
        if a.numel() < 2:
            return None
        a = a[:2].view(1, 2)
    elif a.dim() == 2:
        if a.shape[-1] < 2:
            return None
        a = a[:, :2]
    else:
        a = a.reshape(a.shape[0], -1)
        if a.shape[-1] < 2:
            return None
        a = a[:, :2]
    return a


def _extract_curved_metadata_from_batch(batch, device, dtype, target_hw):
    cone_mask = None
    depth_map = None
    if "degrade_gt_mask" in batch and torch.is_tensor(batch["degrade_gt_mask"]):
        cone_mask = _ensure_4d(batch["degrade_gt_mask"].to(device=device, dtype=dtype)).clamp(0.0, 1.0)
        if cone_mask.shape[-2:] != target_hw:
            cone_mask = F.interpolate(cone_mask, size=target_hw, mode="nearest")
    if "degrade_gt_depth" in batch and torch.is_tensor(batch["degrade_gt_depth"]):
        depth_map = _ensure_4d(batch["degrade_gt_depth"].to(device=device, dtype=dtype)).clamp(0.0, 1.0)
        if depth_map.shape[-2:] != target_hw:
            depth_map = F.interpolate(depth_map, size=target_hw, mode="bilinear", align_corners=False)
    apex_xy = _extract_apex_xy_from_batch(batch, device, dtype)
    return cone_mask, depth_map, apex_xy


def _prepare_model_geometry_inputs(cfg, batch, bad_center, good_center, target_hw):
    if _resolve_tgc_geometry(cfg) != "curved":
        return None
    if batch is None:
        return None
    bad = _ensure_4d(bad_center)
    good = _ensure_4d(good_center)
    if bad.shape[-2:] != target_hw:
        bad = F.interpolate(bad, size=target_hw, mode="bilinear", align_corners=False)
    if good.shape[-2:] != target_hw:
        good = F.interpolate(good, size=target_hw, mode="bilinear", align_corners=False)
    cone_mask, depth_map, apex_xy = _extract_curved_metadata_from_batch(
        batch,
        bad.device,
        bad.dtype,
        target_hw,
    )
    if cone_mask is None and depth_map is None and apex_xy is None:
        return None
    geo = {}
    if cone_mask is not None:
        geo["cone_mask"] = cone_mask
    if depth_map is not None:
        geo["depth_map"] = depth_map
    if apex_xy is not None:
        geo["apex_xy"] = apex_xy
    return geo


def _forward_generator_with_geometry(model, frames_in, geometry=None):
    if geometry is None:
        return model(frames_in)

    accepts = getattr(model, "_accepts_geometry_kwarg", None)
    if accepts is None:
        try:
            accepts = "geometry" in inspect.signature(model.forward).parameters
        except Exception:
            accepts = False
        setattr(model, "_accepts_geometry_kwarg", bool(accepts))

    if accepts:
        return model(frames_in, geometry=geometry)
    return model(frames_in)


def _is_gain_applied_output_enabled(cfg):
    train_cfg = cfg.get("train", {}) or {}
    return bool(train_cfg.get("use_gain_applied_output_everywhere", True))


def _resolve_gain_bounds(cfg):
    gain_min = float(cfg.get("train", {}).get("gain_min", 0.6))
    gain_max = float(cfg.get("train", {}).get("gain_max", 1.6))
    if gain_min > gain_max:
        gain_min, gain_max = gain_max, gain_min
    return gain_min, gain_max


def _resolve_degradation_gt_vis_num_samples(cfg, vis_split="val", fallback=4):
    train_cfg = cfg.get("train", {}) or {}
    split_key = str(vis_split or "val").strip().lower()
    split_specific_key = f"degradation_gt_vis_num_samples_{split_key}"
    raw = train_cfg.get(
        split_specific_key,
        train_cfg.get("degradation_gt_vis_num_samples", fallback),
    )
    try:
        num_samples = int(raw)
    except Exception:
        num_samples = int(fallback)
    return max(1, num_samples)


def _resolve_degradation_gt_vis_aug_modes(cfg, vis_split="val"):
    train_cfg = cfg.get("train", {}) or {}
    split_key = str(vis_split or "val").strip().lower()
    split_specific_key = f"degradation_gt_vis_{split_key}_aug_modes"
    raw = train_cfg.get(
        split_specific_key,
        train_cfg.get("degradation_gt_vis_aug_modes", []),
    )
    if raw is None:
        return []
    if isinstance(raw, str):
        raw_modes = [raw]
    elif isinstance(raw, (list, tuple)):
        raw_modes = list(raw)
    else:
        raw_modes = [raw]

    resolved = []
    for mode_raw in raw_modes:
        mode = str(mode_raw).strip().lower()
        if mode in ("", "none", "off", "false", "0"):
            continue
        alias = {
            "hflip": "hflip",
            "flip": "hflip",
            "horizontal": "hflip",
            "horizontal_flip": "hflip",
            "vflip": "vflip",
            "vertical": "vflip",
            "vertical_flip": "vflip",
            "flipud": "vflip",
            "rot180": "rot180",
            "r180": "rot180",
            "rotate180": "rot180",
            "rotate_180": "rot180",
            "shiftx": "shiftx",
            "xshift": "shiftx",
            "translatex": "shiftx",
            "tx": "shiftx",
            "shifty": "shifty",
            "yshift": "shifty",
            "translatey": "shifty",
            "ty": "shifty",
        }.get(mode, None)
        if alias is None:
            continue
        mode = alias
        if mode not in resolved:
            resolved.append(mode)
    return resolved


def _apply_degradation_gt_vis_aug_col(col, mode):
    col_4d = _ensure_4d(col)
    mode = str(mode).strip().lower()
    if mode == "hflip":
        return torch.flip(col_4d, dims=[-1]).contiguous(), "hf"
    if mode == "vflip":
        return torch.flip(col_4d, dims=[-2]).contiguous(), "vf"
    if mode == "rot180":
        return torch.flip(col_4d, dims=[-2, -1]).contiguous(), "r180"
    if mode == "shiftx":
        shift = max(1, int(round(col_4d.shape[-1] * 0.12)))
        return torch.roll(col_4d, shifts=shift, dims=-1).contiguous(), "sx"
    if mode == "shifty":
        shift = max(1, int(round(col_4d.shape[-2] * 0.12)))
        return torch.roll(col_4d, shifts=shift, dims=-2).contiguous(), "sy"
    return None, None


def _resolve_degradation_gt_gain_direction(cfg):
    """
    Synthetic EchoNet currently stores degradation gain (good->bad).
    Training predicts correction gain (bad->good), so we invert by default.
    """
    train_cfg = cfg.get("train", {}) or {}
    mode = str(train_cfg.get("degradation_gt_gain_direction", "degradation")).strip().lower()
    if mode in ("correction", "corrective", "inverse", "inv"):
        return "correction"
    return "degradation"


def _use_degradation_gt_mask_weighting(cfg):
    """
    Controls whether degradation-GT gain supervision is weighted by degrade_gt_mask.
    Default keeps legacy behavior (True).
    """
    train_cfg = cfg.get("train", {}) or {}
    return bool(train_cfg.get("degradation_gt_use_mask_weighting", True))


def _prepare_gain_map(cfg, gain_map, target_hw):
    gain = _ensure_4d(gain_map)
    if gain.shape[-2:] != target_hw:
        gain = F.interpolate(gain, size=target_hw, mode="bilinear", align_corners=False)
    gain_min, gain_max = _resolve_gain_bounds(cfg)
    return gain.clamp(min=gain_min, max=gain_max)


def _gt_gain_to_correction_target(cfg, gt_gain):
    gain = _ensure_4d(gt_gain)
    if _resolve_degradation_gt_gain_direction(cfg) == "degradation":
        gain = 1.0 / gain.clamp_min(1e-4)
    gain_min, gain_max = _resolve_gain_bounds(cfg)
    return gain.clamp(min=gain_min, max=gain_max)


def _correction_delta_from_gain(cfg, bad_ref, gain_pred):
    bad = _ensure_4d(bad_ref)
    gain = _prepare_gain_map(cfg, gain_pred, bad.shape[-2:])
    pred = (bad * gain).clamp(0.0, 1.0)
    return bad - pred


def _has_gain_map(aux):
    return isinstance(aux, dict) and torch.is_tensor(aux.get("gain", None))


def _resolve_effective_output(cfg, pred, aux, bad_center):
    """
    Route image-space objectives/eval to bad*gain when enabled and available.
    Returns (effective_pred, used_gain_path).
    """
    pred_4d = _ensure_4d(pred)
    bad_4d = _ensure_4d(bad_center)
    if pred_4d.shape[-2:] != bad_4d.shape[-2:]:
        pred_4d = F.interpolate(pred_4d, size=bad_4d.shape[-2:], mode="bilinear", align_corners=False)

    if not (_is_gain_applied_output_enabled(cfg) and _has_gain_map(aux)):
        return pred_4d, False

    gain = _prepare_gain_map(cfg, aux["gain"], bad_4d.shape[-2:])
    return (bad_4d * gain).clamp(0.0, 1.0), True


def _gain_mode_active(cfg, aux_dict):
    return _is_gain_applied_output_enabled(cfg) and _has_gain_map(aux_dict)


def _normalize_gain_for_vis(cfg, gain_map_4d):
    """
    Normalize gain maps for visualization.
    Default uses fixed [gain_min, gain_max] to avoid near-constant maps
    appearing black due to per-sample min/max scaling.
    """
    use_fixed = bool((cfg.get("train", {}) or {}).get("gain_vis_use_fixed_range", True))
    g = _ensure_4d(gain_map_4d)
    if use_fixed:
        gain_min = float(cfg.get("train", {}).get("gain_min", 0.6))
        gain_max = float(cfg.get("train", {}).get("gain_max", 1.6))
        if gain_min > gain_max:
            gain_min, gain_max = gain_max, gain_min
        denom = max(gain_max - gain_min, 1e-6)
        return ((g - gain_min) / denom).clamp(0.0, 1.0)

    # Legacy behavior: per-sample dynamic min/max normalization.
    gmin = g.amin(dim=(-2, -1), keepdim=True)
    gmax = g.amax(dim=(-2, -1), keepdim=True)
    return ((g - gmin) / (gmax - gmin + 1e-6)).clamp(0.0, 1.0)


def _ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _collect_loader_batches(loader, max_batches):
    """
    Collect up to `max_batches` batches from `loader`.
    Visual reporting paths shuffle this list before sampling columns.
    """
    batches = []
    loader_iter = iter(loader)
    for _ in range(max_batches):
        try:
            batches.append(next(loader_iter))
        except StopIteration:
            break
    return batches


def _random_sample_indices(batch_size, max_count):
    """
    Return up to `max_count` unique random indices from `[0, batch_size)`.
    """
    sample_count = max(0, min(int(batch_size), int(max_count)))
    if sample_count <= 0:
        return []
    return torch.randperm(batch_size).tolist()[:sample_count]


def _format_eval_title_prefix(epoch):
    """
    Shared title prefix for eval plots where `epoch=None` means test-only run.
    """
    return "Test Set" if epoch is None else f"Epoch {int(epoch):04d}"


def _forward_eval_prediction(cfg, batch, G, frames, bad_center, good_center):
    """
    Shared generator forward path for evaluation/visualization:
    build input -> pass geometry -> resolve final effective output.
    """
    frames_in, _ = _build_generator_input(frames, bad_center, cfg)
    geo = _prepare_model_geometry_inputs(cfg, batch, bad_center, good_center, frames_in.shape[-2:])
    pred_raw, aux = _extract_pred_and_aux(_forward_generator_with_geometry(G, frames_in, geometry=geo))
    pred = _ensure_4d(pred_raw)
    # Routes to image-space output used for evaluation (optionally bad*gain path).
    pred, _ = _resolve_effective_output(cfg, pred, aux, bad_center)
    return pred, aux


def _resize_eval_references_to_pred(bad_center, good_center, pred):
    """
    Align reference frames with model output resolution for consistent metrics.
    """
    if bad_center.shape[-2:] != pred.shape[-2:]:
        bad_eval = F.interpolate(bad_center, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    else:
        bad_eval = bad_center
    if good_center.shape[-2:] != pred.shape[-2:]:
        good_eval = F.interpolate(good_center, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    else:
        good_eval = good_center
    return bad_eval, good_eval


def _prepare_eval_mask_and_depth(cfg, batch, bad_eval, good_eval, target_hw):
    """
    Centralized wrapper so all eval views use the same masking/depth logic.
    """
    return _resolve_eval_mask_and_depth(
        cfg,
        batch,
        bad_eval,
        good_eval,
        target_hw,
    )


def _prepare_optional_gain_supervision(cfg, batch, aux, device):
    """
    Resolve optional synthetic gain supervision tensors for paired metrics.
    Returns `(gain_pred_batch, gt_gain_batch, gt_mask_batch)` or `(None, None, None)`.
    """
    gain_pred_batch = None
    gt_gain_batch = None
    gt_mask_batch = None
    if ("gain" in aux) and ("degrade_gt_gain" in batch):
        # Convert stored degradation gain into correction-domain gain target.
        gt_gain_batch = _gt_gain_to_correction_target(
            cfg, _ensure_4d(batch["degrade_gt_gain"].to(device))
        )
        gt_mask_batch = (
            _ensure_4d(batch["degrade_gt_mask"].to(device)).clamp(0.0, 1.0)
            if "degrade_gt_mask" in batch
            else torch.ones_like(gt_gain_batch)
        )
        gain_pred_batch = _prepare_gain_map(cfg, aux["gain"], gt_gain_batch.shape[-2:])
        if gt_mask_batch.shape[-2:] != gt_gain_batch.shape[-2:]:
            gt_mask_batch = F.interpolate(
                gt_mask_batch, size=gt_gain_batch.shape[-2:], mode="nearest"
            )
    return gain_pred_batch, gt_gain_batch, gt_mask_batch

@torch.no_grad()
def save_multiple_samples(epoch, val_loader, G, device, out_dir, num_samples=4, cfg=None):
    """
    Save up to `num_samples` sample triplets (bad | pred | good) from validation loader.
    Iterates val_loader (stops early at max_batches) and collects triplets until num_samples reached.
    Saves:
      - samples/epoch_XXX_i.png  (individual triplets)
      - samples/epoch_XXX_grid.png  (tiled overview)
    """
    os.makedirs(out_dir, exist_ok=True)

    G.eval()
    count = 0

    for batch in val_loader:
        if count >= num_samples:
            break

        frames = batch["frames"].to(device)
        bad_center = batch["bad_center"].to(device)
        good_center = batch["good_center"].to(device)

        pred, _ = _forward_eval_prediction(cfg or {}, batch, G, frames, bad_center, good_center)

        # ---- ensure each image is [1,H,W] and stack to [3,1,H,W] ----
        trip = torch.stack([
            bad_center.squeeze(0),     # [1,H,W]
            pred.squeeze(0),           # [1,H,W]
            good_center.squeeze(0)     # [1,H,W]
        ], dim=0)                      # => [3,1,H,W]

        grid = make_grid(
            trip,
            nrow=3,
            normalize=False
        )

        save_image(
            grid,
            os.path.join(out_dir, f"sample_epoch{epoch}_{count}.png")
        )

        count += 1

@torch.no_grad()
def save_samples_grid(cfg, epoch, loader, G, device, out_path, num_samples=4, max_batches=32):
    """
    Save a single PNG with num_samples columns. Each column is 3 images (bad, pred, good).
    - loader: validation DataLoader
    - G: generator
    - out_path: path to save final PNG
    - max_batches: maximum batches to sample (we pull up to this many then shuffle)
    """

    G.eval()
    collected_cols = []

    # --- 1) Collect up to max_batches batches from loader into memory, then shuffle them ---
    batches_list = _collect_loader_batches(loader, max_batches)

    if not batches_list:
        # fallback: nothing in loader
        raise RuntimeError("Validation loader yielded no batches to sample from.")

    random.shuffle(batches_list)  # shuffle order of batches

    for batch in batches_list:
        # stop if we already collected enough columns
        if len(collected_cols) >= num_samples:
            break

        # expected keys in batch
        try:
            frames = batch["frames"].to(device)         # [B,T,1,H,W]
            bad_center = batch["bad_center"].to(device) # [B,1,H,W]
            good_center = batch["good_center"].to(device)
        except Exception as e:
            raise RuntimeError(f"Validation batch missing expected tensors: {batch.keys()}") from e

        # prepare input and run generator
        pred, _ = _forward_eval_prediction(cfg, batch, G, frames, bad_center, good_center)

        # pred expected shape: [B,1,H,W] or [B,H,W] or [1,1,H,W] etc.
        # Normalize pred, bad_center, good_center to shape [B,1,H,W]
        pred = _ensure_4d(pred)
        bad_center = _ensure_4d(bad_center)
        good_center = _ensure_4d(good_center)

        batch_size = pred.shape[0]

        # Randomize item order inside batch and take only what we still need.
        needed = num_samples - len(collected_cols)
        sample_indices = _random_sample_indices(batch_size, needed)
        for idx in sample_indices:
            pred_item = pred[idx : idx + 1].cpu()  # [1,1,H,W]
            bad_item = bad_center[idx : idx + 1].cpu()
            good_item = good_center[idx : idx + 1].cpu()
            col = torch.cat([bad_item, pred_item, good_item], dim=0)  # [3,C,H,W]
            collected_cols.append(col)

    if not collected_cols:
        # nothing collected — create a small placeholder image
        raise RuntimeError("No validation samples collected for saving samples grid.")

    # Keep only the requested number of columns (in case more were collected)
    if len(collected_cols) > num_samples:
        collected_cols = collected_cols[:num_samples]

    # collected_cols: list of [3,1,H,W]
    cols = torch.stack(collected_cols, dim=0)   # [N,3,1,H,W]
    num_columns, _, channels, height, width = cols.shape
    # flatten column-wise (NO PERMUTE)
    flat = cols.view(-1, channels, height, width)  # [3*num_columns,C,H,W]

    grid = make_grid(
        flat,
        nrow=num_columns,  # num_columns columns
        padding=2,
        normalize=False
    )

    # Save
    _ensure_parent_dir(out_path)
    save_image(grid, out_path)

@torch.no_grad()
def save_gain_samples_grid(
    cfg,
    epoch,
    loader,
    G,
    device,
    out_path,
    num_samples=4,
    max_batches=128,
    verbose=False,
):
    """
    Save a grid visualizing predicted gain maps:
    rows = [bad, gain, corrected, good]
    columns = different samples
    """

    G.eval()
    collected_cols = []

    # Collect up to max_batches from validation and shuffle to avoid
    # deterministic, neighboring-window columns in the gain grid.
    batches_list = _collect_loader_batches(loader, max_batches)

    if not batches_list:
        if verbose:
            print("[WARN] Gain sample grid skipped: validation loader yielded no batches.")
        return False

    random.shuffle(batches_list)

    for batch in batches_list:
        if len(collected_cols) >= num_samples:
            break

        frames = batch["frames"].to(device)
        bad = batch["bad_center"].to(device)
        good = batch["good_center"].to(device)

        pred, aux = _forward_eval_prediction(cfg, batch, G, frames, bad, good)

        if "gain" not in aux:
            continue  # generator not in gain mode

        gain = aux["gain"]

        pred = _ensure_4d(pred)
        bad = _ensure_4d(bad)
        good = _ensure_4d(good)
        gain = _ensure_4d(gain)
        assert bad.min() >= 0 and bad.max() <= 1
        assert pred.min() >= 0 and pred.max() <= 1
        assert good.min() >= 0 and good.max() <= 1

        batch_size = pred.shape[0]
        needed = num_samples - len(collected_cols)
        sample_indices = _random_sample_indices(batch_size, needed)
        for idx in sample_indices:
            if len(collected_cols) >= num_samples:
                break

            # Normalize gain for visualization (fixed-range by default).
            gain_item = gain[idx : idx + 1]
            gain_item_vis = _normalize_gain_for_vis(cfg, gain_item).cpu()

            col = torch.cat(
                [
                    bad[idx : idx + 1].cpu(),   # bad
                    gain_item_vis,              # gain (visualized)
                    pred[idx : idx + 1].cpu(),  # corrected
                    good[idx : idx + 1].cpu(),  # good
                ],
                dim=0,
            )  # [4,1,H,W]

            collected_cols.append(col)

    if not collected_cols:
        if verbose:
            print(
                "[WARN] Gain sample grid skipped: model outputs did not contain a `gain` map. "
                "Check `train.predict_gain` and generator type."
            )
        return False

    cols = torch.stack(collected_cols, dim=0)  # [N,4,1,H,W]
    num_columns, num_rows, channels, height, width = cols.shape

    flat = cols.permute(1, 0, 2, 3, 4).contiguous()
    flat = flat.view(num_rows * num_columns, channels, height, width)

    grid = make_grid(flat, nrow=num_columns, padding=2, normalize=False)

    _ensure_parent_dir(out_path)
    save_image(grid, out_path)
    return True


@torch.no_grad()
def save_gain_gt_comparison_visuals(
    cfg,
    epoch,
    loader,
    G,
    device,
    maps_out_path,
    plots_out_path,
    num_samples=4,
    max_batches=128,
    verbose=False,
    vis_split="val",
):
    """
    Save GT comparison visuals when degradation GT maps are available.
    - maps_out_path: grid with map-wise comparisons
    - plots_out_path: profile + per-sample error plots
    - vis_split: controls split-specific visualization options (e.g. test-only aug views)
    """
    G.eval()
    collected_cols = []
    profile_items = []
    sample_ids = []

    batches_list = _collect_loader_batches(loader, max_batches)

    if not batches_list:
        if verbose:
            print("[WARN] Gain-GT visualizations skipped: validation loader yielded no batches.")
        return False

    random.shuffle(batches_list)
    geometry_mode = _resolve_tgc_geometry(cfg)
    gain_min, gain_max = _resolve_gain_bounds(cfg)
    n_bins = int(cfg.get("train", {}).get("degradation_gt_vis_profile_bins", 48))
    n_bins = max(8, n_bins)

    for batch in batches_list:
        if len(collected_cols) >= num_samples:
            break
        if "degrade_gt_gain" not in batch:
            continue

        frames = batch["frames"].to(device)
        bad = _ensure_4d(batch["bad_center"].to(device))
        good = _ensure_4d(batch["good_center"].to(device))
        gt_gain = _gt_gain_to_correction_target(cfg, _ensure_4d(batch["degrade_gt_gain"].to(device)))
        gt_delta = (
            _ensure_4d(batch["degrade_gt_delta"].to(device))
            if "degrade_gt_delta" in batch
            else None
        )
        gt_mask = (
            _ensure_4d(batch["degrade_gt_mask"].to(device)).clamp(0.0, 1.0)
            if "degrade_gt_mask" in batch
            else torch.ones_like(gt_gain)
        )

        pred, aux = _forward_eval_prediction(cfg, batch, G, frames, bad, good)
        if "gain" not in aux:
            continue

        gain_pred = _prepare_gain_map(cfg, aux["gain"], gt_gain.shape[-2:])
        if bad.shape[-2:] != gt_gain.shape[-2:]:
            bad = F.interpolate(
                bad, size=gt_gain.shape[-2:], mode="bilinear", align_corners=False
            )
        if good.shape[-2:] != gt_gain.shape[-2:]:
            good = F.interpolate(
                good, size=gt_gain.shape[-2:], mode="bilinear", align_corners=False
            )
        if pred.shape[-2:] != gt_gain.shape[-2:]:
            pred = F.interpolate(
                pred, size=gt_gain.shape[-2:], mode="bilinear", align_corners=False
            )

        delta_pred = _correction_delta_from_gain(cfg, bad, gain_pred)
        if gt_delta is None:
            gt_delta = torch.zeros_like(delta_pred)
        elif gt_delta.shape[-2:] != gt_gain.shape[-2:]:
            gt_delta = F.interpolate(
                gt_delta, size=gt_gain.shape[-2:], mode="bilinear", align_corners=False
            )

        gain_err = torch.abs(gain_pred - gt_gain) * gt_mask
        delta_err = torch.abs(delta_pred - gt_delta) * gt_mask

        depth_map = None
        if geometry_mode == "curved":
            cone_meta, depth_meta, apex_meta = _extract_curved_metadata_from_batch(
                batch,
                bad.device,
                bad.dtype,
                gt_gain.shape[-2:],
            )
            _, depth_map = _compute_curved_geometry(
                cfg,
                bad,
                good,
                cone_mask=cone_meta,
                depth_map=depth_meta,
                apex_xy=apex_meta,
            )

        batch_size = gain_pred.shape[0]
        needed = num_samples - len(collected_cols)
        sample_indices = _random_sample_indices(batch_size, needed)
        for b in sample_indices:
            if len(collected_cols) >= num_samples:
                break

            bad_map = bad[b : b + 1]
            pred_img_map = pred[b : b + 1]
            good_map = good[b : b + 1]
            mask_map = gt_mask[b : b + 1]
            pred_gain_map = gain_pred[b : b + 1]
            gt_gain_map = gt_gain[b : b + 1]
            gain_err_map = gain_err[b : b + 1]
            pred_delta_map = delta_pred[b : b + 1]
            gt_delta_map = gt_delta[b : b + 1]
            delta_err_map = delta_err[b : b + 1]

            pred_gain_vis = ((pred_gain_map - gain_min) / (gain_max - gain_min + 1e-6)).clamp(0.0, 1.0)
            gt_gain_vis = ((gt_gain_map - gain_min) / (gain_max - gain_min + 1e-6)).clamp(0.0, 1.0)
            gain_err_vis = (gain_err_map / (gain_err_map.max() + 1e-6)).clamp(0.0, 1.0)

            d_scale = max(
                float(pred_delta_map.abs().max().item()),
                float(gt_delta_map.abs().max().item()),
                1e-3,
            )
            pred_delta_vis = (0.5 + 0.5 * (pred_delta_map / d_scale)).clamp(0.0, 1.0)
            gt_delta_vis = (0.5 + 0.5 * (gt_delta_map / d_scale)).clamp(0.0, 1.0)
            delta_err_vis = (delta_err_map / (delta_err_map.max() + 1e-6)).clamp(0.0, 1.0)

            col = torch.cat(
                [
                    bad_map.cpu(),         # 1) bad frame
                    mask_map.cpu(),        # 2) GT mask
                    pred_gain_vis.cpu(),   # 3) pred gain
                    gt_gain_vis.cpu(),     # 4) gt gain
                    gain_err_vis.cpu(),    # 5) gain abs err
                    pred_delta_vis.cpu(),  # 6) pred delta
                    gt_delta_vis.cpu(),    # 7) gt delta
                    delta_err_vis.cpu(),   # 8) delta abs err
                ],
                dim=0,
            )
            collected_cols.append(col)
            sample_ids.append(f"s{len(sample_ids) + 1}")

            mask2d = mask_map[0, 0]
            den = mask2d.sum().clamp_min(1.0)
            mae = float((gain_err_map[0, 0].sum() / den).item())
            rmse = float(torch.sqrt((((pred_gain_map[0, 0] - gt_gain_map[0, 0]) ** 2) * mask2d).sum() / den + 1e-8).item())
            img_bad_mae = float(((torch.abs(bad_map - good_map) * mask_map).sum() / den).item())
            img_pred_mae = float(((torch.abs(pred_img_map - good_map) * mask_map).sum() / den).item())
            img_improve_pct = 100.0 * (img_bad_mae - img_pred_mae) / max(img_bad_mae, 1e-8)

            if geometry_mode == "curved" and depth_map is not None:
                depth2d = depth_map[b, 0]
                prof_pred = _radial_profile_from_map(
                    pred_gain_map[0, 0], depth2d, mask2d, n_bins=n_bins
                ).detach().cpu().numpy()
                prof_gt = _radial_profile_from_map(
                    gt_gain_map[0, 0], depth2d, mask2d, n_bins=n_bins
                ).detach().cpu().numpy()
            else:
                row_den = mask2d.sum(dim=-1).clamp_min(1e-6)
                prof_pred = ((pred_gain_map[0, 0] * mask2d).sum(dim=-1) / row_den).detach().cpu().numpy()
                prof_gt = ((gt_gain_map[0, 0] * mask2d).sum(dim=-1) / row_den).detach().cpu().numpy()

            profile_items.append(
                {
                    "pred": prof_pred,
                    "gt": prof_gt,
                    "mae": mae,
                    "rmse": rmse,
                    "img_bad_mae": img_bad_mae,
                    "img_pred_mae": img_pred_mae,
                    "img_improve_pct": img_improve_pct,
                }
            )

    aug_modes = _resolve_degradation_gt_vis_aug_modes(cfg, vis_split=vis_split)
    if aug_modes and len(collected_cols) < num_samples:
        base_cols = [col.clone() for col in collected_cols]
        base_ids = list(sample_ids)
        if base_cols and base_ids:
            needed = num_samples - len(collected_cols)
            n_base = len(base_cols)
            n_modes = len(aug_modes)
            for aug_idx in range(needed):
                base_idx = aug_idx % n_base
                cycle = aug_idx // n_base
                mode_idx = (base_idx + cycle) % n_modes
                mode = aug_modes[mode_idx]
                aug_col, aug_tag = _apply_degradation_gt_vis_aug_col(base_cols[base_idx], mode)
                if aug_col is None:
                    continue
                collected_cols.append(aug_col)
                sample_ids.append(f"{base_ids[base_idx]}-{aug_tag}")

    if not collected_cols:
        if verbose:
            print("[WARN] Gain-GT visualizations skipped: no batches with gain+degradation GT.")
        return False

    if len(collected_cols) > num_samples:
        collected_cols = collected_cols[:num_samples]
        sample_ids = sample_ids[:num_samples]
    if len(profile_items) > num_samples:
        profile_items = profile_items[:num_samples]

    cols = torch.stack(collected_cols, dim=0)  # [N,8,1,H,W]
    num_columns, num_rows, channels, height, width = cols.shape
    _ensure_parent_dir(maps_out_path)
    row_labels = [
        "Bad",
        "GT Mask",
        "Pred Gain",
        "GT Gain",
        "|Gain Err|",
        "Pred Delta",
        "GT Delta",
        "|Delta Err|",
    ]
    maps_saved = False
    try:
        import matplotlib.pyplot as plt

        cols_np = cols.detach().cpu().numpy()  # [N,rows,1,H,W]
        fig, axes = plt.subplots(
            num_rows,
            num_columns,
            figsize=(max(3.2, 2.0 * num_columns), max(4.5, 1.6 * num_rows)),
            squeeze=False,
        )
        for r in range(num_rows):
            for c in range(num_columns):
                ax = axes[r][c]
                ax.imshow(cols_np[c, r, 0], cmap="gray", vmin=0.0, vmax=1.0, aspect="auto")
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    sample_label = sample_ids[c] if c < len(sample_ids) else f"s{c + 1}"
                    ax.set_title(sample_label, fontsize=8)
                if c == 0:
                    label = row_labels[r] if r < len(row_labels) else f"row {r + 1}"
                    ax.set_ylabel(
                        label,
                        fontsize=8,
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=28,
                    )
        fig.tight_layout(pad=0.2, w_pad=0.1, h_pad=0.1)
        fig.savefig(maps_out_path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        maps_saved = True
    except Exception as e:
        if verbose:
            print(f"[WARN] Could not render labeled gain-GT maps: {e}")

    if not maps_saved:
        flat = cols.permute(1, 0, 2, 3, 4).contiguous().view(
            num_rows * num_columns, channels, height, width
        )
        grid = make_grid(flat, nrow=num_columns, padding=2, normalize=False)
        save_image(grid, maps_out_path)

    try:
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
        ax_prof, ax_gain_err, ax_img_err = axes
        prop_cycle = plt.rcParams.get("axes.prop_cycle", None)
        palette = prop_cycle.by_key().get("color", []) if hasattr(prop_cycle, "by_key") else []
        shown_profiles = profile_items[:num_samples]
        shown_sample_ids = sample_ids[: len(shown_profiles)]
        for i, item in enumerate(shown_profiles):
            x = np.linspace(0.0, 1.0, num=len(item["pred"]))
            color = palette[(i - 1) % len(palette)] if palette else None
            sample_label = shown_sample_ids[i] if i < len(shown_sample_ids) else f"s{i + 1}"
            ax_prof.plot(x, item["gt"], linestyle="--", linewidth=1.5, color=color, label=f"GT {sample_label}")
            ax_prof.plot(x, item["pred"], linewidth=1.5, color=color, label=f"Pred {sample_label}")
        ax_prof.set_title(f"Gain Profiles vs GT ({geometry_mode})")
        ax_prof.set_xlabel("Normalized Depth")
        ax_prof.set_ylabel("Gain")
        ax_prof.grid(alpha=0.3)
        ax_prof.legend(fontsize=7, ncol=2)

        ids = np.arange(len(shown_profiles))
        maes = [it["mae"] for it in shown_profiles]
        rmses = [it["rmse"] for it in shown_profiles]
        ax_gain_err.bar(ids - 0.18, maes, width=0.36, label="MAE")
        ax_gain_err.bar(ids + 0.18, rmses, width=0.36, label="RMSE")
        ax_gain_err.set_xticks(ids)
        ax_gain_err.set_xticklabels(shown_sample_ids, rotation=35, ha="right", fontsize=7)
        ax_gain_err.set_xlabel("Sample")
        ax_gain_err.set_title("Per-sample Gain Errors")
        ax_gain_err.set_ylabel("Error")
        ax_gain_err.grid(alpha=0.3, axis="y")
        ax_gain_err.legend()

        bad_maes = [it["img_bad_mae"] for it in shown_profiles]
        pred_maes = [it["img_pred_mae"] for it in shown_profiles]
        improve = [it["img_improve_pct"] for it in shown_profiles]
        ax_img_err.bar(ids - 0.18, bad_maes, width=0.36, label="Bad->Good MAE")
        ax_img_err.bar(ids + 0.18, pred_maes, width=0.36, label="Pred->Good MAE")
        ax_img_err.set_xticks(ids)
        ax_img_err.set_xticklabels(shown_sample_ids, rotation=35, ha="right", fontsize=7)
        ax_img_err.set_xlabel("Sample")
        mean_improve = float(np.mean(improve)) if improve else 0.0
        ax_img_err.set_title(f"Image MAE vs Good (mean {mean_improve:+.1f}%)")
        ax_img_err.set_ylabel("Masked MAE")
        ax_img_err.grid(alpha=0.3, axis="y")
        for idx, imp in enumerate(improve):
            y = max(bad_maes[idx], pred_maes[idx])
            yoff = 0.03 * max(max(bad_maes + pred_maes), 1e-4)
            ax_img_err.text(ids[idx], y + yoff, f"{imp:+.1f}%", ha="center", va="bottom", fontsize=7)
        ax_img_err.legend(fontsize=7)

        title_prefix = _format_eval_title_prefix(epoch)
        fig.suptitle(f"{title_prefix} - Gain vs Synthetic GT")
        fig.tight_layout()
        _ensure_parent_dir(plots_out_path)
        fig.savefig(plots_out_path, dpi=150)
        plt.close(fig)
    except Exception as ex:
        if verbose:
            print(f"[WARN] Failed to save gain-GT profile plots: {ex}")

    return True


@torch.no_grad()
def save_paired_quality_comparison_visuals(
    cfg,
    epoch,
    loader,
    G,
    device,
    triplets_out_path,
    plots_out_path,
    num_samples=6,
    max_batches=128,
    verbose=False,
):
    """
    Save paired quality visuals comparing bad vs enhanced against good reference.
    - triplets_out_path: labeled image grid (rows: bad/enhanced/good)
    - plots_out_path: metric comparison plots and signed improvements
    """
    from utils.ssim import ssim

    G.eval()
    sample_items = []

    batches_list = _collect_loader_batches(loader, max_batches)

    if not batches_list:
        if verbose:
            print("[WARN] Paired-quality visualizations skipped: loader yielded no batches.")
        return False

    random.shuffle(batches_list)
    eval_cfg = _resolve_eval_cfg(cfg, "val")
    patch_eval_patches = int(eval_cfg.get("patch_eval_patches", 5))
    eval_hist_bins = _resolve_eval_hist_bins(cfg, eval_cfg)
    eval_depth_bins = _resolve_eval_depth_bins(cfg, eval_cfg)

    for batch in batches_list:
        if len(sample_items) >= num_samples:
            break

        if not all(k in batch for k in ("frames", "bad_center", "good_center")):
            continue

        frames = batch["frames"].to(device)
        bad_center = _ensure_4d(batch["bad_center"].to(device))
        good_center = _ensure_4d(batch["good_center"].to(device))
        pred, aux = _forward_eval_prediction(cfg, batch, G, frames, bad_center, good_center)

        bad_eval, good_eval = _resize_eval_references_to_pred(bad_center, good_center, pred)
        eval_mask, eval_depth_map = _prepare_eval_mask_and_depth(
            cfg,
            batch,
            bad_eval,
            good_eval,
            pred.shape[-2:],
        )

        gain_pred_batch, gt_gain_batch, gt_mask_batch = _prepare_optional_gain_supervision(
            cfg,
            batch,
            aux,
            device,
        )

        batch_size = pred.shape[0]
        needed = num_samples - len(sample_items)
        sample_indices = _random_sample_indices(batch_size, needed)
        for bi in sample_indices:
            if len(sample_items) >= num_samples:
                break

            bad = bad_eval[bi : bi + 1]
            enh = pred[bi : bi + 1]
            good = good_eval[bi : bi + 1]
            mask = eval_mask[bi : bi + 1].clamp(0.0, 1.0)
            mask_den = mask.sum().clamp_min(1.0)

            l1_bad = float(F.l1_loss(bad, good).item())
            l1_enh = float(F.l1_loss(enh, good).item())
            ssim_bad = float(ssim(bad, good).item())
            ssim_enh = float(ssim(enh, good).item())
            psnr_bad = float(psnr(bad, good))
            psnr_enh = float(psnr(enh, good))
            gradcorr_bad = float((1.0 - gradient_correlation_loss(bad, good)).item())
            gradcorr_enh = float((1.0 - gradient_correlation_loss(enh, good)).item())

            patch_size = min(32, enh.shape[-1] // 4, enh.shape[-2] // 4)
            if patch_size >= 8:
                patch_l1_bad = float(
                    patch_reconstruction_loss(
                        bad,
                        good,
                        patch_size=patch_size,
                        deterministic=True,
                        num_patches=patch_eval_patches,
                    ).item()
                )
                patch_l1_enh = float(
                    patch_reconstruction_loss(
                        enh,
                        good,
                        patch_size=patch_size,
                        deterministic=True,
                        num_patches=patch_eval_patches,
                    ).item()
                )
            else:
                patch_l1_bad = l1_bad
                patch_l1_enh = l1_enh

            hist_bad = float(1.0 - histogram_loss(bad, good).item())
            hist_enh = float(1.0 - histogram_loss(enh, good).item())
            masked_l1_bad = float((((bad - good).abs() * mask).sum() / mask_den).item())
            masked_l1_enh = float((((enh - good).abs() * mask).sum() / mask_den).item())
            masked_ssim_bad = float(ssim(bad * mask, good * mask).item())
            masked_ssim_enh = float(ssim(enh * mask, good * mask).item())

            mask2d = mask[0, 0]
            if float(mask2d.sum().item()) >= 16.0:
                p_vals = _masked_values_np(enh[0, 0], mask2d)
                g_vals = _masked_values_np(good[0, 0], mask2d)
                b_vals = _masked_values_np(bad[0, 0], mask2d)
                hist_wd_bad = float(_hist_wasserstein_from_values(b_vals, g_vals, bins=eval_hist_bins))
                hist_wd_enh = float(_hist_wasserstein_from_values(p_vals, g_vals, bins=eval_hist_bins))
                hist_wd_depth_bad = float(
                    _depth_binned_hist_wd_from_maps(
                        bad[0, 0],
                        good[0, 0],
                        eval_depth_map[bi, 0],
                        mask2d,
                        hist_bins=eval_hist_bins,
                        depth_bins=eval_depth_bins,
                    )
                )
                hist_wd_depth_enh = float(
                    _depth_binned_hist_wd_from_maps(
                        enh[0, 0],
                        good[0, 0],
                        eval_depth_map[bi, 0],
                        mask2d,
                        hist_bins=eval_hist_bins,
                        depth_bins=eval_depth_bins,
                    )
                )
            else:
                hist_wd_bad = float("nan")
                hist_wd_enh = float("nan")
                hist_wd_depth_bad = float("nan")
                hist_wd_depth_enh = float("nan")

            tgc_improve, tgc_err_enh = tgc_profile_improvement(enh, bad, good)
            _, tgc_err_bad = tgc_profile_improvement(bad, bad, good)
            tgc_corr_enh = tgc_profile_correlation(enh, good)
            tgc_corr_bad = tgc_profile_correlation(bad, good)

            gain_gt_mae_bad = float("nan")
            gain_gt_mae_enh = float("nan")
            gain_gt_rmse_bad = float("nan")
            gain_gt_rmse_enh = float("nan")
            if gain_pred_batch is not None and gt_gain_batch is not None and gt_mask_batch is not None:
                gain_pred_map = gain_pred_batch[bi : bi + 1]
                gt_gain_map = gt_gain_batch[bi : bi + 1]
                gt_mask_map = gt_mask_batch[bi : bi + 1]
                if gt_gain_map.shape[-2:] != gain_pred_map.shape[-2:]:
                    gt_gain_map = F.interpolate(
                        gt_gain_map, size=gain_pred_map.shape[-2:], mode="bilinear", align_corners=False
                    )
                    gt_mask_map = F.interpolate(
                        gt_mask_map, size=gain_pred_map.shape[-2:], mode="nearest"
                    )
                gt_mask_map = gt_mask_map.clamp(0.0, 1.0)
                gain_den = gt_mask_map.sum().clamp_min(1.0)
                bad_gain_map = torch.ones_like(gt_gain_map)
                gain_gt_mae_bad = float(
                    (((bad_gain_map - gt_gain_map).abs() * gt_mask_map).sum() / gain_den).item()
                )
                gain_gt_mae_enh = float(
                    (((gain_pred_map - gt_gain_map).abs() * gt_mask_map).sum() / gain_den).item()
                )
                gain_gt_rmse_bad = float(
                    torch.sqrt(
                        ((((bad_gain_map - gt_gain_map) ** 2) * gt_mask_map).sum() / gain_den) + 1e-8
                    ).item()
                )
                gain_gt_rmse_enh = float(
                    torch.sqrt(
                        ((((gain_pred_map - gt_gain_map) ** 2) * gt_mask_map).sum() / gain_den) + 1e-8
                    ).item()
                )

            sample_items.append(
                {
                    "bad_img": bad.detach().cpu(),
                    "enh_img": enh.detach().cpu(),
                    "good_img": good.detach().cpu(),
                    "L1_bad": l1_bad,
                    "L1_pred": l1_enh,
                    "SSIM_bad": ssim_bad,
                    "SSIM_pred": ssim_enh,
                    "PSNR_bad": psnr_bad,
                    "PSNR_pred": psnr_enh,
                    "GradCorr_bad": gradcorr_bad,
                    "GradCorr_pred": gradcorr_enh,
                    "PatchL1_bad": patch_l1_bad,
                    "PatchL1_pred": patch_l1_enh,
                    "MaskedL1_bad": masked_l1_bad,
                    "MaskedL1_pred": masked_l1_enh,
                    "MaskedSSIM_bad": masked_ssim_bad,
                    "MaskedSSIM_pred": masked_ssim_enh,
                    "Histogram_bad": hist_bad,
                    "Histogram_pred": hist_enh,
                    "HistWD_bad": hist_wd_bad,
                    "HistWD_pred": hist_wd_enh,
                    "HistWDDepth_bad": hist_wd_depth_bad,
                    "HistWDDepth_pred": hist_wd_depth_enh,
                    "TGCProfileErr_bad": float(tgc_err_bad),
                    "TGCProfileErr_pred": float(tgc_err_enh),
                    "TGCProfileCorr_bad": float(tgc_corr_bad),
                    "TGCProfileCorr_pred": float(tgc_corr_enh),
                    "TGCImprove_bad": 0.0,
                    "TGCImprove_pred": float(tgc_improve),
                    "GainGT_MAE_bad": gain_gt_mae_bad,
                    "GainGT_MAE_pred": gain_gt_mae_enh,
                    "GainGT_RMSE_bad": gain_gt_rmse_bad,
                    "GainGT_RMSE_pred": gain_gt_rmse_enh,
                }
            )

    if not sample_items:
        if verbose:
            print("[WARN] Paired-quality visualizations skipped: no usable paired samples found.")
        return False

    # 1) Labeled triplet grid: rows = bad/enhanced/good, columns = samples.
    _ensure_parent_dir(triplets_out_path)
    try:
        import matplotlib.pyplot as plt

        num_rows = 3
        num_columns = len(sample_items)
        fig, axes = plt.subplots(
            num_rows,
            num_columns,
            figsize=(max(4.5, 2.0 * num_columns), 6.2),
            squeeze=False,
        )
        row_labels = ["Bad", "Enhanced", "Good"]
        for c, item in enumerate(sample_items):
            row_imgs = [item["bad_img"], item["enh_img"], item["good_img"]]
            for r in range(num_rows):
                ax = axes[r][c]
                arr = row_imgs[r][0, 0].numpy()
                ax.imshow(arr, cmap="gray", vmin=0.0, vmax=1.0, aspect="auto")
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"s{c + 1}", fontsize=8)
                if c == 0:
                    ax.set_ylabel(
                        row_labels[r],
                        fontsize=8,
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=26,
                    )
        title_prefix = _format_eval_title_prefix(epoch)
        fig.suptitle(f"{title_prefix} - Bad vs Enhanced vs Good", fontsize=11)
        fig.tight_layout()
        fig.savefig(triplets_out_path, dpi=170, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        if verbose:
            print(f"[WARN] Could not render labeled paired triplets: {exc}")
        try:
            cols = []
            target_hw = sample_items[0]["enh_img"].shape[-2:]
            for item in sample_items:
                bad = item["bad_img"]
                enh = item["enh_img"]
                good = item["good_img"]
                if bad.shape[-2:] != target_hw:
                    bad = F.interpolate(bad, size=target_hw, mode="bilinear", align_corners=False)
                if enh.shape[-2:] != target_hw:
                    enh = F.interpolate(enh, size=target_hw, mode="bilinear", align_corners=False)
                if good.shape[-2:] != target_hw:
                    good = F.interpolate(good, size=target_hw, mode="bilinear", align_corners=False)
                cols.append(torch.cat([bad, enh, good], dim=0))
            stacked = torch.stack(cols, dim=0)
            n_cols = stacked.shape[0]
            num_rows = stacked.shape[1]
            flat = stacked.permute(1, 0, 2, 3, 4).contiguous().view(
                num_rows * n_cols, 1, target_hw[0], target_hw[1]
            )
            grid = make_grid(flat, nrow=n_cols, padding=2, normalize=False)
            save_image(grid, triplets_out_path)
        except Exception as grid_exc:
            if verbose:
                print(f"[WARN] Could not save fallback paired triplet grid: {grid_exc}")

    # 2) Metric comparison plots (adds FID/Wasserstein/gain-focused views).
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        def _signed_improvement(metric_key, direction, item):
            bad_v = float(item.get(f"{metric_key}_bad", float("nan")))
            pred_v = float(item.get(f"{metric_key}_pred", float("nan")))
            if not np.isfinite(bad_v) or not np.isfinite(pred_v):
                return float("nan")
            if direction == "higher":
                return pred_v - bad_v
            return bad_v - pred_v

        ids = np.arange(len(sample_items))
        sample_labels = [f"s{i + 1}" for i in ids]
        fig, axes = plt.subplots(3, 2, figsize=(16, 13))

        def _plot_pair(ax, metric_key, direction, title=None):
            bad_vals = np.asarray([float(it.get(f"{metric_key}_bad", float("nan"))) for it in sample_items], dtype=np.float64)
            pred_vals = np.asarray([float(it.get(f"{metric_key}_pred", float("nan"))) for it in sample_items], dtype=np.float64)
            valid = np.isfinite(bad_vals) & np.isfinite(pred_vals)
            if not np.any(valid):
                ax.set_title(f"{metric_key} (no finite data)")
                ax.axis("off")
                return float("nan")
            ax.plot(ids[valid], bad_vals[valid], marker="o", linestyle="--", linewidth=1.4, label="Bad -> Good")
            ax.plot(ids[valid], pred_vals[valid], marker="o", linestyle="-", linewidth=1.6, label="Enhanced -> Good")
            ax.set_xticks(ids)
            ax.set_xticklabels(sample_labels)
            ax.set_xlabel("Sample")
            ax.set_ylabel(metric_key if title is None else title)
            imp_vals = [_signed_improvement(metric_key, direction, sample_items[i]) for i in np.where(valid)[0]]
            imp_vals = [v for v in imp_vals if np.isfinite(v)]
            mean_imp = float(np.mean(imp_vals)) if imp_vals else float("nan")
            if title is None:
                ax.set_title(f"{metric_key} (mean signed improve {mean_imp:+.4f})")
            else:
                ax.set_title(f"{title} (mean signed improve {mean_imp:+.4f})")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            return mean_imp

        _plot_pair(axes[0, 0], "PSNR", "higher")
        _plot_pair(axes[0, 1], "SSIM", "higher")
        _plot_pair(axes[1, 0], "L1", "lower")

        # Wasserstein panel (histogram and depth-binned variants).
        ax_wd = axes[1, 1]
        wd_bad = np.asarray([float(it.get("HistWD_bad", float("nan"))) for it in sample_items], dtype=np.float64)
        wd_pred = np.asarray([float(it.get("HistWD_pred", float("nan"))) for it in sample_items], dtype=np.float64)
        wd_valid = np.isfinite(wd_bad) & np.isfinite(wd_pred)
        wd_depth_bad = np.asarray([float(it.get("HistWDDepth_bad", float("nan"))) for it in sample_items], dtype=np.float64)
        wd_depth_pred = np.asarray([float(it.get("HistWDDepth_pred", float("nan"))) for it in sample_items], dtype=np.float64)
        wd_depth_valid = np.isfinite(wd_depth_bad) & np.isfinite(wd_depth_pred)
        if np.any(wd_valid):
            ax_wd.plot(ids[wd_valid], wd_bad[wd_valid], marker="o", linestyle="--", linewidth=1.4, label="HistWD Bad->Good")
            ax_wd.plot(ids[wd_valid], wd_pred[wd_valid], marker="o", linestyle="-", linewidth=1.6, label="HistWD Enh->Good")
        if np.any(wd_depth_valid):
            ax_wd.plot(
                ids[wd_depth_valid],
                wd_depth_bad[wd_depth_valid],
                marker="s",
                linestyle="--",
                linewidth=1.2,
                alpha=0.85,
                label="DepthWD Bad->Good",
            )
            ax_wd.plot(
                ids[wd_depth_valid],
                wd_depth_pred[wd_depth_valid],
                marker="s",
                linestyle="-",
                linewidth=1.4,
                alpha=0.9,
                label="DepthWD Enh->Good",
            )
        if np.any(wd_valid) or np.any(wd_depth_valid):
            wd_imp = [v for v in (wd_bad - wd_pred) if np.isfinite(v)]
            wd_depth_imp = [v for v in (wd_depth_bad - wd_depth_pred) if np.isfinite(v)]
            mean_wd_imp = float(np.mean(wd_imp)) if wd_imp else float("nan")
            mean_wd_depth_imp = float(np.mean(wd_depth_imp)) if wd_depth_imp else float("nan")
            ax_wd.set_xticks(ids)
            ax_wd.set_xticklabels(sample_labels)
            ax_wd.set_xlabel("Sample")
            ax_wd.set_ylabel("Wasserstein Distance")
            ax_wd.set_title(
                f"Wasserstein Distances (HistWD {mean_wd_imp:+.4f}, DepthWD {mean_wd_depth_imp:+.4f})"
            )
            ax_wd.grid(alpha=0.3)
            ax_wd.legend(fontsize=7)
        else:
            ax_wd.set_title("Wasserstein Distances (no finite data)")
            ax_wd.axis("off")

        # Gain panel (TGC profile metrics + optional GT gain MAE).
        ax_gain = axes[2, 0]
        err_bad = np.asarray([float(it.get("TGCProfileErr_bad", float("nan"))) for it in sample_items], dtype=np.float64)
        err_pred = np.asarray([float(it.get("TGCProfileErr_pred", float("nan"))) for it in sample_items], dtype=np.float64)
        err_valid = np.isfinite(err_bad) & np.isfinite(err_pred)
        corr_bad = np.asarray([float(it.get("TGCProfileCorr_bad", float("nan"))) for it in sample_items], dtype=np.float64)
        corr_pred = np.asarray([float(it.get("TGCProfileCorr_pred", float("nan"))) for it in sample_items], dtype=np.float64)
        corr_valid = np.isfinite(corr_bad) & np.isfinite(corr_pred)
        if np.any(err_valid):
            ax_gain.plot(ids[err_valid], err_bad[err_valid], marker="o", linestyle="--", linewidth=1.4, label="TGC Err Bad")
            ax_gain.plot(ids[err_valid], err_pred[err_valid], marker="o", linestyle="-", linewidth=1.6, label="TGC Err Enh")
        if np.any(corr_valid):
            ax_gain.plot(
                ids[corr_valid],
                corr_bad[corr_valid],
                marker="^",
                linestyle="--",
                linewidth=1.2,
                alpha=0.85,
                label="TGC Corr Bad",
            )
            ax_gain.plot(
                ids[corr_valid],
                corr_pred[corr_valid],
                marker="^",
                linestyle="-",
                linewidth=1.4,
                alpha=0.9,
                label="TGC Corr Enh",
            )
        gain_mae_bad = np.asarray([float(it.get("GainGT_MAE_bad", float("nan"))) for it in sample_items], dtype=np.float64)
        gain_mae_pred = np.asarray([float(it.get("GainGT_MAE_pred", float("nan"))) for it in sample_items], dtype=np.float64)
        gain_mae_valid = np.isfinite(gain_mae_bad) & np.isfinite(gain_mae_pred)
        if np.any(gain_mae_valid):
            ax_gain.plot(
                ids[gain_mae_valid],
                gain_mae_bad[gain_mae_valid],
                marker="s",
                linestyle="--",
                linewidth=1.1,
                alpha=0.8,
                label="GainGT MAE Bad",
            )
            ax_gain.plot(
                ids[gain_mae_valid],
                gain_mae_pred[gain_mae_valid],
                marker="s",
                linestyle="-",
                linewidth=1.3,
                alpha=0.9,
                label="GainGT MAE Enh",
            )
        if np.any(err_valid) or np.any(corr_valid) or np.any(gain_mae_valid):
            tgc_imp = np.asarray([float(it.get("TGCImprove_pred", float("nan"))) for it in sample_items], dtype=np.float64)
            tgc_imp = tgc_imp[np.isfinite(tgc_imp)]
            mean_tgc_imp = float(np.mean(tgc_imp)) if tgc_imp.size > 0 else float("nan")
            ax_gain.set_xticks(ids)
            ax_gain.set_xticklabels(sample_labels)
            ax_gain.set_xlabel("Sample")
            ax_gain.set_ylabel("Gain / TGC Metrics")
            ax_gain.set_title(f"Gain Metrics (mean TGCImprove {mean_tgc_imp:+.4f})")
            ax_gain.grid(alpha=0.3)
            ax_gain.legend(fontsize=7)
        else:
            ax_gain.set_title("Gain Metrics (no finite data)")
            ax_gain.axis("off")

        # Build summary improvements, including distribution-level FID/Frechet/KID.
        summary_specs = [
            ("PSNR", "higher"),
            ("SSIM", "higher"),
            ("L1", "lower"),
            ("GradCorr", "higher"),
            ("PatchL1", "lower"),
            ("MaskedL1", "lower"),
            ("MaskedSSIM", "higher"),
            ("Histogram", "higher"),
            ("HistWD", "lower"),
            ("HistWDDepth", "lower"),
            ("TGCProfileErr", "lower"),
            ("TGCProfileCorr", "higher"),
            ("TGCImprove", "higher"),
            ("GainGT_MAE", "lower"),
            ("GainGT_RMSE", "lower"),
        ]

        clip_extra_means = {}
        if tgc_distribution_metrics is not None:
            try:
                enh_frames = [
                    _to_gray_2d_frame(it["enh_img"][0, 0].numpy()) for it in sample_items
                ]
                bad_frames = [
                    _to_gray_2d_frame(it["bad_img"][0, 0].numpy()) for it in sample_items
                ]
                good_frames = [
                    _to_gray_2d_frame(it["good_img"][0, 0].numpy()) for it in sample_items
                ]
                dist_enh = tgc_distribution_metrics(
                    enh_frames,
                    good_frames,
                    compute_fid=True,
                    compute_kid=True,
                )
                dist_bad = tgc_distribution_metrics(
                    bad_frames,
                    good_frames,
                    compute_fid=True,
                    compute_kid=True,
                )
                for out_name, src_key in (
                    ("FID", "fid"),
                    ("FrechetDist", "frechet_distance"),
                    ("KID", "kid"),
                ):
                    bad_v = float(dist_bad.get(src_key, float("nan")))
                    pred_v = float(dist_enh.get(src_key, float("nan")))
                    if np.isfinite(bad_v) and np.isfinite(pred_v):
                        clip_extra_means[out_name] = bad_v - pred_v
            except Exception as exc:
                if verbose:
                    print(f"[WARN] Could not compute paired distribution metrics (FID/Frechet/KID): {exc}")

        ax_sum = axes[2, 1]
        sum_names = []
        sum_means = []
        sum_stds = []
        for metric_key, direction in summary_specs:
            vals = [_signed_improvement(metric_key, direction, it) for it in sample_items]
            vals = [v for v in vals if np.isfinite(v)]
            if not vals:
                continue
            sum_names.append(metric_key)
            sum_means.append(float(np.mean(vals)))
            sum_stds.append(float(np.std(vals)))

        for extra_name, extra_mean in clip_extra_means.items():
            sum_names.append(extra_name)
            sum_means.append(float(extra_mean))
            sum_stds.append(0.0)

        if sum_names:
            order = list(np.argsort(np.asarray(sum_means))[::-1])
            names_ord = [sum_names[i] for i in order]
            means_ord = [sum_means[i] for i in order]
            stds_ord = [sum_stds[i] for i in order]
            y = np.arange(len(names_ord))
            colors = ["#59A14F" if v >= 0 else "#E15759" for v in means_ord]
            ax_sum.barh(y, means_ord, xerr=stds_ord, color=colors, alpha=0.92)
            ax_sum.axvline(0.0, color="#444444", linewidth=1.1)
            ax_sum.set_yticks(y)
            ax_sum.set_yticklabels(names_ord)
            ax_sum.invert_yaxis()
            ax_sum.set_xlabel("Signed improvement (+ better)")
            ax_sum.set_title("Mean Improvement Summary")
            ax_sum.grid(True, axis="x", alpha=0.3)
        else:
            ax_sum.set_title("Mean Improvement Summary (no finite data)")
            ax_sum.axis("off")

        title_prefix = _format_eval_title_prefix(epoch)
        fig.suptitle(f"{title_prefix} - Paired Quality Metrics (PSNR/SSIM/L1 + FID/WD + Gain)", fontsize=12)
        fig.tight_layout()
        _ensure_parent_dir(plots_out_path)
        fig.savefig(plots_out_path, dpi=150)
        plt.close(fig)
    except Exception as exc:
        if verbose:
            print(f"[WARN] Failed to save paired-quality metric plots: {exc}")

    return True


@torch.no_grad()
def save_paired_quality_diff_boxplot(
    cfg,
    loader,
    G,
    device,
    out_path,
    out_path_faceted=None,
    out_path_relative=None,
    out_path_relative_faceted=None,
    values_out_path=None,
    values_summary_out_path=None,
    eval_cfg_key="test",
    max_batches=0,
    verbose=False,
):
    """
    Save paired per-sample improvement boxplots (+ jittered points) for paired metrics.
    Produces both absolute and relative-to-bad variants, each as combined and faceted plots.
    Also exports raw per-sample values for downstream split-vs-split plotting.
    Signed improvement is defined so positive values mean enhancement improved over bad input.
    """
    from utils.ssim import ssim

    G.eval()
    eval_cfg = _resolve_eval_cfg(cfg, eval_cfg_key)
    patch_eval_patches = int(eval_cfg.get("patch_eval_patches", 5))
    eval_hist_bins = _resolve_eval_hist_bins(cfg, eval_cfg)
    eval_depth_bins = _resolve_eval_depth_bins(cfg, eval_cfg)
    anatomy_weight_edges = bool(eval_cfg.get("anatomy_weight_edges", True))
    anatomy_nmi_mode = str(eval_cfg.get("anatomy_nmi_mode", "gradient")).strip().lower()
    if anatomy_nmi_mode not in ("intensity", "gradient"):
        anatomy_nmi_mode = "gradient"
    anatomy_nmi_bins = max(8, int(eval_cfg.get("anatomy_nmi_bins", eval_hist_bins)))
    anatomy_eps = max(1e-12, float(eval_cfg.get("anatomy_eps", 1e-6)))

    # Metric collections use "signed improvement": positive always means better.
    deltas = defaultdict(list)
    relative_deltas = defaultdict(list)
    metric_row_details = defaultdict(list)
    metric_direction_map = _resolve_paired_quality_metric_direction(cfg)
    relative_formula_text = (
        "signed_rel = 2 * (s * (enhanced - bad)) / (abs(enhanced) + abs(bad) + eps), "
        "s=+1(higher), s=-1(lower)"
    )
    symmetric_eps = max(1e-12, float(eval_cfg.get("relative_symmetric_eps", 1e-6)))
    total_samples = 0
    dist_max_samples = max(
        0,
        int((cfg.get("train", {}) or {}).get("paired_quality_dist_max_samples", 128)),
    )
    # Reservoir buffers for distribution metrics (FID/KID/Frechet) to cap memory.
    dist_bad_frames = []
    dist_enh_frames = []
    dist_good_frames = []
    dist_seen = 0
    dist_rng = np.random.default_rng(2026)

    def _safe_relative(delta, baseline, floor=1e-3):
        # Small denominator floor prevents unstable relative scores near zero baselines.
        den = max(abs(float(baseline)), float(floor))
        rel = float(delta) / den
        return rel if math.isfinite(rel) else float("nan")

    def _append_metric_export(metric_name, bad_value, enhanced_value, signed_delta, signed_relative):
        # Store both absolute and relative signed deltas with consistent direction metadata.
        direction = _normalize_metric_direction(metric_direction_map.get(metric_name, "higher"))
        delta_v = float(signed_delta)
        rel_v = float(signed_relative)
        if not math.isfinite(delta_v):
            return
        deltas[metric_name].append(delta_v)
        relative_deltas[metric_name].append(rel_v if math.isfinite(rel_v) else float("nan"))
        signed_rel_sym = _signed_relative_symmetric_from_values(
            bad_value,
            enhanced_value,
            direction=direction,
            eps=symmetric_eps,
        )
        metric_row_details[metric_name].append(
            {
                "metric_direction": direction,
                "bad_value": (float(bad_value) if _finite_float(bad_value) is not None else float("nan")),
                "enhanced_value": (
                    float(enhanced_value) if _finite_float(enhanced_value) is not None else float("nan")
                ),
                "signed_delta": delta_v,
                "signed_relative_export": (rel_v if math.isfinite(rel_v) else float("nan")),
                "signed_rel_symmetric": signed_rel_sym,
                "relative_formula": relative_formula_text,
            }
        )

    def _to_u8_gray(frame_tensor):
        arr = _to_gray_2d_frame(frame_tensor.detach().cpu().numpy())
        return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8, copy=False)

    for batch_idx, batch in enumerate(loader):
        if max_batches and int(max_batches) > 0 and batch_idx >= int(max_batches):
            break
        if not all(k in batch for k in ("frames", "bad_center", "good_center")):
            continue

        frames = batch["frames"].to(device)
        bad_center = _ensure_4d(batch["bad_center"].to(device))
        good_center = _ensure_4d(batch["good_center"].to(device))
        pred, aux = _forward_eval_prediction(cfg, batch, G, frames, bad_center, good_center)

        bad_eval, good_eval = _resize_eval_references_to_pred(bad_center, good_center, pred)
        eval_mask, eval_depth_map = _prepare_eval_mask_and_depth(
            cfg,
            batch,
            bad_eval,
            good_eval,
            pred.shape[-2:],
        )

        gain_pred_batch, gt_gain_batch, gt_mask_batch = _prepare_optional_gain_supervision(
            cfg,
            batch,
            aux,
            device,
        )

        batch_size = pred.shape[0]
        for bi in range(batch_size):
            total_samples += 1
            bad = bad_eval[bi : bi + 1]
            enh = pred[bi : bi + 1]
            good = good_eval[bi : bi + 1]
            mask = eval_mask[bi : bi + 1].clamp(0.0, 1.0)
            mask_den = mask.sum().clamp_min(1.0)

            l1_bad = float(F.l1_loss(bad, good).item())
            l1_enh = float(F.l1_loss(enh, good).item())
            ssim_bad = float(ssim(bad, good).item())
            ssim_enh = float(ssim(enh, good).item())
            psnr_bad = float(psnr(bad, good))
            psnr_enh = float(psnr(enh, good))
            gradcorr_bad = float((1.0 - gradient_correlation_loss(bad, good)).item())
            gradcorr_enh = float((1.0 - gradient_correlation_loss(enh, good)).item())

            patch_size = min(32, enh.shape[-1] // 4, enh.shape[-2] // 4)
            if patch_size >= 8:
                patch_l1_bad = float(
                    patch_reconstruction_loss(
                        bad,
                        good,
                        patch_size=patch_size,
                        deterministic=True,
                        num_patches=patch_eval_patches,
                    ).item()
                )
                patch_l1_enh = float(
                    patch_reconstruction_loss(
                        enh,
                        good,
                        patch_size=patch_size,
                        deterministic=True,
                        num_patches=patch_eval_patches,
                    ).item()
                )
            else:
                patch_l1_bad = l1_bad
                patch_l1_enh = l1_enh

            hist_bad = float(1.0 - histogram_loss(bad, good).item())
            hist_enh = float(1.0 - histogram_loss(enh, good).item())
            masked_l1_bad = float((((bad - good).abs() * mask).sum() / mask_den).item())
            masked_l1_enh = float((((enh - good).abs() * mask).sum() / mask_den).item())
            masked_ssim_bad = float(ssim(bad * mask, good * mask).item())
            masked_ssim_enh = float(ssim(enh * mask, good * mask).item())

            anatomy_mask = _resolve_anatomy_focus_mask(
                cfg,
                eval_cfg,
                bad,
                good,
                mask,
                anatomy_eps,
            )
            anatomy_gradcorr_target_bad = float(
                anatomy_gradcorr(
                    bad,
                    good,
                    mask=anatomy_mask,
                    weight_edges=anatomy_weight_edges,
                    eps=anatomy_eps,
                ).item()
            )
            anatomy_gradcorr_target_enh = float(
                anatomy_gradcorr(
                    enh,
                    good,
                    mask=anatomy_mask,
                    weight_edges=anatomy_weight_edges,
                    eps=anatomy_eps,
                ).item()
            )
            anatomy_nmi_target_bad = float(
                anatomy_nmi(
                    bad,
                    good,
                    mask=anatomy_mask,
                    bins=anatomy_nmi_bins,
                    mode=anatomy_nmi_mode,
                    eps=anatomy_eps,
                ).item()
            )
            anatomy_nmi_target_enh = float(
                anatomy_nmi(
                    enh,
                    good,
                    mask=anatomy_mask,
                    bins=anatomy_nmi_bins,
                    mode=anatomy_nmi_mode,
                    eps=anatomy_eps,
                ).item()
            )

            # Positive deltas mean better enhanced output than bad input.
            psnr_delta = psnr_enh - psnr_bad
            ssim_delta = ssim_enh - ssim_bad
            l1_delta = l1_bad - l1_enh
            gradcorr_delta = gradcorr_enh - gradcorr_bad
            patch_l1_delta = patch_l1_bad - patch_l1_enh
            hist_delta = hist_enh - hist_bad
            masked_l1_delta = masked_l1_bad - masked_l1_enh
            masked_ssim_delta = masked_ssim_enh - masked_ssim_bad

            _append_metric_export(
                "PSNR",
                bad_value=psnr_bad,
                enhanced_value=psnr_enh,
                signed_delta=psnr_delta,
                signed_relative=_safe_relative(psnr_delta, psnr_bad),
            )
            _append_metric_export(
                "SSIM",
                bad_value=ssim_bad,
                enhanced_value=ssim_enh,
                signed_delta=ssim_delta,
                signed_relative=_safe_relative(ssim_delta, ssim_bad),
            )
            _append_metric_export(
                "L1",
                bad_value=l1_bad,
                enhanced_value=l1_enh,
                signed_delta=l1_delta,
                signed_relative=_safe_relative(l1_delta, l1_bad),
            )
            _append_metric_export(
                "GradCorr",
                bad_value=gradcorr_bad,
                enhanced_value=gradcorr_enh,
                signed_delta=gradcorr_delta,
                signed_relative=_safe_relative(gradcorr_delta, gradcorr_bad),
            )
            _append_metric_export(
                "PatchL1",
                bad_value=patch_l1_bad,
                enhanced_value=patch_l1_enh,
                signed_delta=patch_l1_delta,
                signed_relative=_safe_relative(patch_l1_delta, patch_l1_bad),
            )
            _append_metric_export(
                "Histogram",
                bad_value=hist_bad,
                enhanced_value=hist_enh,
                signed_delta=hist_delta,
                signed_relative=_safe_relative(hist_delta, hist_bad),
            )
            _append_metric_export(
                "MaskedL1",
                bad_value=masked_l1_bad,
                enhanced_value=masked_l1_enh,
                signed_delta=masked_l1_delta,
                signed_relative=_safe_relative(masked_l1_delta, masked_l1_bad),
            )
            _append_metric_export(
                "MaskedSSIM",
                bad_value=masked_ssim_bad,
                enhanced_value=masked_ssim_enh,
                signed_delta=masked_ssim_delta,
                signed_relative=_safe_relative(masked_ssim_delta, masked_ssim_bad),
            )
            anatomy_gradcorr_target_delta = anatomy_gradcorr_target_enh - anatomy_gradcorr_target_bad
            _append_metric_export(
                "AnatomyGradCorr_Target",
                bad_value=anatomy_gradcorr_target_bad,
                enhanced_value=anatomy_gradcorr_target_enh,
                signed_delta=anatomy_gradcorr_target_delta,
                signed_relative=_safe_relative(
                    anatomy_gradcorr_target_delta,
                    anatomy_gradcorr_target_bad,
                ),
            )
            anatomy_nmi_target_delta = anatomy_nmi_target_enh - anatomy_nmi_target_bad
            _append_metric_export(
                "AnatomyNMI_Target",
                bad_value=anatomy_nmi_target_bad,
                enhanced_value=anatomy_nmi_target_enh,
                signed_delta=anatomy_nmi_target_delta,
                signed_relative=_safe_relative(
                    anatomy_nmi_target_delta,
                    anatomy_nmi_target_bad,
                ),
            )

            if tgc_distribution_metrics is not None and dist_max_samples > 0:
                dist_seen += 1
                bad_u8 = _to_u8_gray(bad[0, 0])
                enh_u8 = _to_u8_gray(enh[0, 0])
                good_u8 = _to_u8_gray(good[0, 0])
                if len(dist_bad_frames) < dist_max_samples:
                    dist_bad_frames.append(bad_u8)
                    dist_enh_frames.append(enh_u8)
                    dist_good_frames.append(good_u8)
                else:
                    # Standard reservoir replacement to keep an unbiased fixed-size sample.
                    j = int(dist_rng.integers(0, dist_seen))
                    if j < dist_max_samples:
                        dist_bad_frames[j] = bad_u8
                        dist_enh_frames[j] = enh_u8
                        dist_good_frames[j] = good_u8

            mask2d = mask[0, 0]
            if float(mask2d.sum().item()) >= 16.0:
                p_vals = _masked_values_np(enh[0, 0], mask2d)
                g_vals = _masked_values_np(good[0, 0], mask2d)
                b_vals = _masked_values_np(bad[0, 0], mask2d)
                wd_bad = _hist_wasserstein_from_values(b_vals, g_vals, bins=eval_hist_bins)
                wd_enh = _hist_wasserstein_from_values(p_vals, g_vals, bins=eval_hist_bins)
                if math.isfinite(wd_bad) and math.isfinite(wd_enh):
                    wd_delta = float(wd_bad - wd_enh)
                    _append_metric_export(
                        "HistWD",
                        bad_value=wd_bad,
                        enhanced_value=wd_enh,
                        signed_delta=wd_delta,
                        signed_relative=_safe_relative(wd_delta, wd_bad),
                    )
                wd_depth_bad = _depth_binned_hist_wd_from_maps(
                    bad[0, 0],
                    good[0, 0],
                    eval_depth_map[bi, 0],
                    mask2d,
                    hist_bins=eval_hist_bins,
                    depth_bins=eval_depth_bins,
                )
                wd_depth_enh = _depth_binned_hist_wd_from_maps(
                    enh[0, 0],
                    good[0, 0],
                    eval_depth_map[bi, 0],
                    mask2d,
                    hist_bins=eval_hist_bins,
                    depth_bins=eval_depth_bins,
                )
                if math.isfinite(wd_depth_bad) and math.isfinite(wd_depth_enh):
                    wd_depth_delta = float(wd_depth_bad - wd_depth_enh)
                    _append_metric_export(
                        "HistWDDepth",
                        bad_value=wd_depth_bad,
                        enhanced_value=wd_depth_enh,
                        signed_delta=wd_depth_delta,
                        signed_relative=_safe_relative(wd_depth_delta, wd_depth_bad),
                    )

            tgc_improve, tgc_err_enh = tgc_profile_improvement(enh, bad, good)
            _, tgc_err_bad = tgc_profile_improvement(bad, bad, good)
            tgc_corr_enh = tgc_profile_correlation(enh, good)
            tgc_corr_bad = tgc_profile_correlation(bad, good)
            if math.isfinite(tgc_err_bad) and math.isfinite(tgc_err_enh):
                tgc_err_delta = float(tgc_err_bad - tgc_err_enh)
                _append_metric_export(
                    "TGCProfileErr",
                    bad_value=tgc_err_bad,
                    enhanced_value=tgc_err_enh,
                    signed_delta=tgc_err_delta,
                    signed_relative=_safe_relative(tgc_err_delta, tgc_err_bad),
                )
            if math.isfinite(tgc_corr_bad) and math.isfinite(tgc_corr_enh):
                tgc_corr_delta = float(tgc_corr_enh - tgc_corr_bad)
                _append_metric_export(
                    "TGCProfileCorr",
                    bad_value=tgc_corr_bad,
                    enhanced_value=tgc_corr_enh,
                    signed_delta=tgc_corr_delta,
                    signed_relative=_safe_relative(tgc_corr_delta, tgc_corr_bad),
                )
            if math.isfinite(tgc_improve):
                _append_metric_export(
                    "TGCImprove",
                    bad_value=tgc_err_bad,
                    enhanced_value=tgc_err_enh,
                    signed_delta=float(tgc_improve),
                    # Already normalized by bad-profile error in tgc_profile_improvement.
                    signed_relative=float(tgc_improve),
                )

            if gain_pred_batch is not None and gt_gain_batch is not None and gt_mask_batch is not None:
                gain_pred_map = gain_pred_batch[bi : bi + 1]
                gt_gain_map = gt_gain_batch[bi : bi + 1]
                gt_mask_map = gt_mask_batch[bi : bi + 1]
                if gt_gain_map.shape[-2:] != gain_pred_map.shape[-2:]:
                    gt_gain_map = F.interpolate(
                        gt_gain_map, size=gain_pred_map.shape[-2:], mode="bilinear", align_corners=False
                    )
                    gt_mask_map = F.interpolate(
                        gt_mask_map, size=gain_pred_map.shape[-2:], mode="nearest"
                    )
                gt_mask_map = gt_mask_map.clamp(0.0, 1.0)
                gain_den = gt_mask_map.sum().clamp_min(1.0)
                bad_gain_map = torch.ones_like(gt_gain_map)
                gain_mae_bad = (((bad_gain_map - gt_gain_map).abs() * gt_mask_map).sum() / gain_den).item()
                gain_mae_enh = (((gain_pred_map - gt_gain_map).abs() * gt_mask_map).sum() / gain_den).item()
                gain_rmse_bad = torch.sqrt(
                    ((((bad_gain_map - gt_gain_map) ** 2) * gt_mask_map).sum() / gain_den) + 1e-8
                ).item()
                gain_rmse_enh = torch.sqrt(
                    ((((gain_pred_map - gt_gain_map) ** 2) * gt_mask_map).sum() / gain_den) + 1e-8
                ).item()
                gain_mae_delta = float(gain_mae_bad - gain_mae_enh)
                gain_rmse_delta = float(gain_rmse_bad - gain_rmse_enh)
                _append_metric_export(
                    "GainGT_MAE",
                    bad_value=gain_mae_bad,
                    enhanced_value=gain_mae_enh,
                    signed_delta=gain_mae_delta,
                    signed_relative=_safe_relative(gain_mae_delta, gain_mae_bad),
                )
                _append_metric_export(
                    "GainGT_RMSE",
                    bad_value=gain_rmse_bad,
                    enhanced_value=gain_rmse_enh,
                    signed_delta=gain_rmse_delta,
                    signed_relative=_safe_relative(gain_rmse_delta, gain_rmse_bad),
                )

    # Add set-level distribution deltas to the boxplots as single-value metrics.
    if (
        tgc_distribution_metrics is not None
        and dist_bad_frames
        and dist_enh_frames
        and dist_good_frames
    ):
        try:
            dist_bad = tgc_distribution_metrics(
                dist_bad_frames,
                dist_good_frames,
                compute_fid=True,
                compute_kid=True,
            )
            dist_enh = tgc_distribution_metrics(
                dist_enh_frames,
                dist_good_frames,
                compute_fid=True,
                compute_kid=True,
            )
            for metric_name, metric_key in (("FID", "fid"), ("KID", "kid")):
                bad_v = float(dist_bad.get(metric_key, float("nan")))
                enh_v = float(dist_enh.get(metric_key, float("nan")))
                if math.isfinite(bad_v) and math.isfinite(enh_v):
                    metric_delta = float(bad_v - enh_v)
                    _append_metric_export(
                        metric_name,
                        bad_value=bad_v,
                        enhanced_value=enh_v,
                        signed_delta=metric_delta,
                        signed_relative=_safe_relative(metric_delta, bad_v),
                    )
        except Exception as exc:
            if verbose:
                print(f"[WARN] Could not compute paired-quality boxplot FID/KID: {exc}")

    metric_order = [
        "PSNR",
        "SSIM",
        "L1",
        "GradCorr",
        "PatchL1",
        "Histogram",
        "MaskedL1",
        "MaskedSSIM",
        "AnatomyGradCorr_Target",
        "AnatomyNMI_Target",
        "HistWD",
        "HistWDDepth",
        "FID",
        "KID",
        "TGCProfileErr",
        "TGCProfileCorr",
        "TGCImprove",
        "GainGT_MAE",
        "GainGT_RMSE",
    ]
    if out_path_faceted is None:
        stem, ext = os.path.splitext(out_path)
        out_path_faceted = f"{stem}_faceted{ext}"
    if out_path_relative is None:
        stem, ext = os.path.splitext(out_path)
        out_path_relative = f"{stem}_relative{ext}"
    if out_path_relative_faceted is None:
        stem, ext = os.path.splitext(out_path_relative)
        out_path_relative_faceted = f"{stem}_faceted{ext}"
    if values_out_path is None:
        stem, _ = os.path.splitext(out_path)
        values_out_path = f"{stem}_values.csv"
    if values_summary_out_path is None:
        stem, _ = os.path.splitext(values_out_path)
        values_summary_out_path = f"{stem}_summary.json"

    # Persist long-form raw values so we can later plot test vs validation side-by-side.
    values_saved_ok = True
    split_name = str(eval_cfg_key or "eval").strip().lower() or "eval"
    try:
        fieldnames = [
            "split",
            "eval_cfg_key",
            "value_type",
            "metric",
            "sample_index",
            "value",
            "total_samples",
            "metric_direction",
            "bad_value",
            "enhanced_value",
            "signed_delta",
            "signed_rel_symmetric",
            "relative_formula",
        ]
        rows = []
        summary = {
            "split": split_name,
            "eval_cfg_key": str(eval_cfg_key),
            "total_samples": int(total_samples),
            "relative_formula": relative_formula_text,
            "metric_direction": {
                metric_name: _normalize_metric_direction(metric_direction_map.get(metric_name, "higher"))
                for metric_name in metric_order
            },
            "metrics": {"absolute": {}, "relative": {}},
        }
        for value_type in ("absolute", "relative"):
            for metric_name in metric_order:
                detail_rows = metric_row_details.get(metric_name, [])
                finite_vals = []
                sample_idx = 0
                for detail in detail_rows:
                    value = (
                        detail.get("signed_delta", float("nan"))
                        if value_type == "absolute"
                        else detail.get("signed_relative_export", float("nan"))
                    )
                    value = float(value)
                    if not math.isfinite(value):
                        continue
                    finite_vals.append(value)
                    rows.append(
                        {
                            "split": split_name,
                            "eval_cfg_key": str(eval_cfg_key),
                            "value_type": value_type,
                            "metric": metric_name,
                            "sample_index": int(sample_idx),
                            "value": float(value),
                            "total_samples": int(total_samples),
                            "metric_direction": detail.get("metric_direction"),
                            "bad_value": detail.get("bad_value"),
                            "enhanced_value": detail.get("enhanced_value"),
                            "signed_delta": detail.get("signed_delta"),
                            "signed_rel_symmetric": detail.get("signed_rel_symmetric"),
                            "relative_formula": detail.get("relative_formula", relative_formula_text),
                        }
                    )
                    sample_idx += 1
                finite = np.asarray(finite_vals, dtype=np.float64)
                metric_summary = {"count": int(finite.size)}
                if finite.size > 0:
                    metric_summary.update(
                        {
                            "mean": float(np.mean(finite)),
                            "median": float(np.median(finite)),
                            "std": float(np.std(finite)),
                            "min": float(np.min(finite)),
                            "max": float(np.max(finite)),
                        }
                    )
                summary["metrics"][value_type][metric_name] = metric_summary

        _ensure_parent_dir(values_out_path)
        with open(values_out_path, "w", newline="", encoding="utf-8") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

        _ensure_parent_dir(values_summary_out_path)
        with open(values_summary_out_path, "w", encoding="utf-8") as f_json:
            json.dump(summary, f_json, indent=2, ensure_ascii=True)
    except Exception as exc:
        values_saved_ok = False
        if verbose:
            print(f"[WARN] Failed to save paired-quality diff raw values: {exc}")

    try:
        import matplotlib.pyplot as plt

        def _collect_finite_data(metric_map, selected_metrics=None):
            names = []
            values = []
            ordered_metrics = selected_metrics if selected_metrics is not None else metric_order
            for metric_name in ordered_metrics:
                vals = np.asarray(metric_map.get(metric_name, []), dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                if finite.size > 0:
                    names.append(metric_name)
                    values.append(finite)
            return names, values

        def _save_boxplot_pair(
            metric_map,
            main_out_path,
            faceted_out_path,
            value_label,
            title_text,
            faceted_title,
            selected_metrics=None,
            display_name_map=None,
        ):
            available, data = _collect_finite_data(metric_map, selected_metrics=selected_metrics)
            if not available:
                if verbose:
                    print(f"[WARN] Paired-quality diff boxplot skipped ({value_label}): no finite metric deltas.")
                return False

            display_name_map = display_name_map or {}
            display_labels = [display_name_map.get(name, name) for name in available]
            fig_w = max(12.0, 0.9 * len(available) + 2.5)
            fig, ax = plt.subplots(1, 1, figsize=(fig_w, 6.5))
            bp = ax.boxplot(data, labels=display_labels, patch_artist=True, showfliers=False)
            for box in bp["boxes"]:
                box.set_facecolor("#9ecae1")
                box.set_alpha(0.72)
            for med in bp["medians"]:
                med.set_color("#1f1f1f")
                med.set_linewidth(1.6)

            rng = np.random.default_rng(42)
            for idx, vals in enumerate(data, start=1):
                x = rng.normal(loc=idx, scale=0.055, size=len(vals))
                ax.scatter(x, vals, s=13, alpha=0.45, color="#2a6f9e", edgecolors="none")

            ax.axhline(0.0, color="#444444", linewidth=1.1)
            y_label = value_label
            all_abs = np.abs(np.concatenate(data)) if data else np.array([], dtype=np.float64)
            non_zero_abs = all_abs[all_abs > 0]
            if non_zero_abs.size >= 5:
                lo = float(np.percentile(non_zero_abs, 5))
                hi = float(np.percentile(non_zero_abs, 95))
                if hi > max(lo, 1e-8) * 20.0:
                    linthresh = max(1e-3, float(np.percentile(non_zero_abs, 25)))
                    ax.set_yscale("symlog", linthresh=linthresh)
                    y_label = f"{value_label} (symlog)"
            ax.set_ylabel(y_label)
            ax.set_xlabel("Metric")
            ax.set_title(title_text)
            ax.grid(True, axis="y", alpha=0.25)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            fig.tight_layout()
            _ensure_parent_dir(main_out_path)
            fig.savefig(main_out_path, dpi=150)
            plt.close(fig)

            # Also save per-metric faceted boxplots with independent y-scales.
            n = len(available)
            n_cols = 4
            n_rows = int(math.ceil(n / float(n_cols)))
            fig2, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(max(12.0, 3.1 * n_cols), max(3.6, 2.9 * n_rows)),
                squeeze=False,
            )
            rng2 = np.random.default_rng(123)
            for i, metric_name in enumerate(available):
                r = i // n_cols
                c = i % n_cols
                axm = axes[r][c]
                finite = data[i]
                bp_m = axm.boxplot([finite], positions=[1], widths=0.5, patch_artist=True, showfliers=False)
                for box in bp_m["boxes"]:
                    box.set_facecolor("#a1d99b")
                    box.set_alpha(0.75)
                for med in bp_m["medians"]:
                    med.set_color("#1f1f1f")
                    med.set_linewidth(1.5)
                xj = rng2.normal(loc=1.0, scale=0.045, size=len(finite))
                axm.scatter(xj, finite, s=12, alpha=0.45, color="#2171b5", edgecolors="none")
                axm.axhline(0.0, color="#444444", linewidth=1.0)
                axm.set_xlim(0.65, 1.35)
                axm.set_xticks([])
                axm.set_title(display_name_map.get(metric_name, metric_name), fontsize=9)
                axm.grid(True, axis="y", alpha=0.25)
                q05 = float(np.percentile(finite, 5))
                q95 = float(np.percentile(finite, 95))
                spread = max(q95 - q05, 1e-6)
                pad = 0.15 * spread
                axm.set_ylim(q05 - pad, q95 + pad)

            for j in range(n, n_rows * n_cols):
                r = j // n_cols
                c = j % n_cols
                axes[r][c].axis("off")

            fig2.suptitle(faceted_title, fontsize=11)
            fig2.tight_layout()
            _ensure_parent_dir(faceted_out_path)
            fig2.savefig(faceted_out_path, dpi=150)
            plt.close(fig2)
            return True

        abs_ok = _save_boxplot_pair(
            deltas,
            out_path,
            out_path_faceted,
            "Signed improvement (+ better)",
            (
                f"Paired improvement distribution "
                f"(per-sample + set-level FID/KID, n={total_samples})"
            ),
            (
                f"Per-metric improvements (independent y-scales; "
                f"per-sample + set-level FID/KID, n={total_samples})"
            ),
        )
        rel_ok = _save_boxplot_pair(
            relative_deltas,
            out_path_relative,
            out_path_relative_faceted,
            "Relative signed improvement (+ better)",
            (
                f"Relative paired improvement distribution "
                f"(vs bad baseline; includes set-level FID/KID, n={total_samples})"
            ),
            (
                f"Per-metric relative improvements (independent y-scales; "
                f"vs bad baseline; includes set-level FID/KID, n={total_samples})"
            ),
        )
        anatomy_metric_names = ["AnatomyGradCorr_Target", "AnatomyNMI_Target"]
        anatomy_labels = {
            "AnatomyGradCorr_Target": "Anatomy GradCorr vs Target",
            "AnatomyNMI_Target": "Anatomy NMI vs Target",
        }
        stem_abs, ext_abs = os.path.splitext(out_path)
        stem_rel, ext_rel = os.path.splitext(out_path_relative)
        _save_boxplot_pair(
            deltas,
            f"{stem_abs}_anatomy{ext_abs}",
            f"{stem_abs}_anatomy_faceted{ext_abs}",
            "Signed improvement (+ better)",
            f"Anatomy-target improvement distribution (n={total_samples})",
            f"Anatomy-target improvements (independent y-scales; n={total_samples})",
            selected_metrics=anatomy_metric_names,
            display_name_map=anatomy_labels,
        )
        _save_boxplot_pair(
            relative_deltas,
            f"{stem_rel}_anatomy{ext_rel}",
            f"{stem_rel}_anatomy_faceted{ext_rel}",
            "Relative signed improvement (+ better)",
            f"Relative anatomy-target improvement distribution (n={total_samples})",
            f"Relative anatomy-target improvements (independent y-scales; n={total_samples})",
            selected_metrics=anatomy_metric_names,
            display_name_map=anatomy_labels,
        )
        return bool(abs_ok and rel_ok and values_saved_ok)
    except Exception as exc:
        if verbose:
            print(f"[WARN] Failed to save paired-quality diff boxplot: {exc}")
        return False


def _load_paired_quality_value_map(values_csv_path, value_type):
    metric_order = []
    metric_values = defaultdict(list)

    with open(values_csv_path, "r", newline="", encoding="utf-8") as f_csv:
        reader = csv.DictReader(f_csv)
        required_cols = {"value_type", "metric", "value"}
        if not required_cols.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"CSV {values_csv_path} missing required columns: "
                f"{sorted(required_cols)}"
            )
        for row in reader:
            if str(row.get("value_type", "")).strip().lower() != str(value_type).strip().lower():
                continue
            metric_name = str(row.get("metric", "")).strip()
            if not metric_name:
                continue
            try:
                value = float(row.get("value", "nan"))
            except Exception:
                continue
            if not math.isfinite(value):
                continue
            if metric_name not in metric_values:
                metric_order.append(metric_name)
            metric_values[metric_name].append(value)

    metric_map = {
        metric_name: np.asarray(vals, dtype=np.float64)
        for metric_name, vals in metric_values.items()
        if len(vals) > 0
    }
    if not metric_map:
        raise ValueError(
            f"No finite rows with value_type={value_type!r} found in {values_csv_path}"
        )
    return metric_order, metric_map


def save_val_test_side_by_side_boxplot_from_values(
    test_values_csv,
    val_values_csv,
    out_path,
    value_type="relative",
    title=None,
    metric_subset=None,
    display_name_map=None,
    verbose=False,
):
    """
    Build a grouped (test vs val) paired-quality boxplot from exported values CSVs.
    Test boxes are blue, validation boxes are orange.
    """
    try:
        test_order, test_map = _load_paired_quality_value_map(test_values_csv, value_type=value_type)
        _, val_map = _load_paired_quality_value_map(val_values_csv, value_type=value_type)
    except Exception as exc:
        if verbose:
            print(f"[WARN] Failed to load paired-quality values CSVs for side-by-side boxplot: {exc}")
        return False

    shared_metrics = [m for m in test_order if m in val_map]
    if metric_subset is not None:
        allowed = {str(m) for m in metric_subset}
        shared_metrics = [m for m in shared_metrics if m in allowed]
    if not shared_metrics:
        if verbose:
            print(
                "[WARN] Side-by-side paired-quality boxplot skipped: "
                "no shared metrics between test and validation CSVs."
            )
        return False

    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        display_name_map = display_name_map or {}
        n = len(shared_metrics)
        fig_w = max(12.0, 0.95 * n + 3.0)
        fig, ax = plt.subplots(1, 1, figsize=(fig_w, 6.8))

        centers = np.arange(1, n + 1, dtype=np.float64)
        offset = 0.18
        width = 0.32

        test_data = [test_map[m] for m in shared_metrics]
        val_data = [val_map[m] for m in shared_metrics]
        bp_test = ax.boxplot(
            test_data,
            positions=centers - offset,
            widths=width,
            patch_artist=True,
            showfliers=False,
        )
        bp_val = ax.boxplot(
            val_data,
            positions=centers + offset,
            widths=width,
            patch_artist=True,
            showfliers=False,
        )

        test_color = "#4C78A8"  # blue
        val_color = "#F58518"   # orange
        for box in bp_test["boxes"]:
            box.set_facecolor(test_color)
            box.set_alpha(0.36)
        for box in bp_val["boxes"]:
            box.set_facecolor(val_color)
            box.set_alpha(0.36)
        for med in bp_test["medians"] + bp_val["medians"]:
            med.set_color("#1f1f1f")
            med.set_linewidth(1.5)

        rng = np.random.default_rng(2026)
        for idx, metric_name in enumerate(shared_metrics):
            test_vals = test_map[metric_name]
            val_vals = val_map[metric_name]
            xt = rng.normal(loc=centers[idx] - offset, scale=0.032, size=test_vals.size)
            xv = rng.normal(loc=centers[idx] + offset, scale=0.032, size=val_vals.size)
            ax.scatter(xt, test_vals, s=11, alpha=0.38, color=test_color, edgecolors="none")
            ax.scatter(xv, val_vals, s=11, alpha=0.38, color=val_color, edgecolors="none")

        all_abs = np.abs(np.concatenate(test_data + val_data))
        non_zero_abs = all_abs[all_abs > 0.0]
        y_label = (
            "Relative signed improvement (+ better)"
            if str(value_type).strip().lower() == "relative"
            else "Signed improvement (+ better)"
        )
        if non_zero_abs.size >= 5:
            lo = float(np.percentile(non_zero_abs, 5))
            hi = float(np.percentile(non_zero_abs, 95))
            if hi > max(lo, 1e-8) * 20.0:
                linthresh = max(1e-3, float(np.percentile(non_zero_abs, 25)))
                ax.set_yscale("symlog", linthresh=linthresh)
                y_label = f"{y_label} (symlog)"

        ax.axhline(0.0, color="#444444", linewidth=1.1)
        ax.set_xticks(centers)
        ax.set_xticklabels(
            [display_name_map.get(metric_name, metric_name) for metric_name in shared_metrics],
            rotation=32,
            ha="right",
        )
        ax.set_xlabel("Metric")
        ax.set_ylabel(y_label)
        if title is None:
            title = (
                "Relative paired improvement distribution: test vs validation"
                if str(value_type).strip().lower() == "relative"
                else "Paired improvement distribution: test vs validation"
            )
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(
            handles=[
                Patch(facecolor=test_color, edgecolor=test_color, alpha=0.36, label="Test"),
                Patch(facecolor=val_color, edgecolor=val_color, alpha=0.36, label="Validation"),
            ],
            loc="best",
        )

        fig.tight_layout()
        _ensure_parent_dir(out_path)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return True
    except Exception as exc:
        if verbose:
            print(f"[WARN] Failed to save val/test side-by-side paired-quality boxplot: {exc}")
        return False


def _save_feature_map_grid(feat, path, max_ch=16, pad=2):
    """
    feat: tensor [B,C,Hf,Wf] (we expect B=1 or will take first sample)
    Saves grid of up to max_ch channel maps (each treated as a single-channel image).
    """
    _ensure_parent_dir(path)
    if feat.dim() == 4:
        feat = feat[0]  # take first in batch -> [C,H,W]
    elif feat.dim() == 3:
        pass
    else:
        raise RuntimeError("Unexpected feat dims: " + str(tuple(feat.shape)))

    C, Hf, Wf = feat.shape
    nch = min(C, max_ch)
    # select first nch channels
    sel = feat[:nch].detach().cpu()
    # normalize each channel independently (0..1)
    ch_min = sel.view(nch, -1).min(dim=1)[0].view(nch,1,1)
    ch_max = sel.view(nch, -1).max(dim=1)[0].view(nch,1,1)
    denom = (ch_max - ch_min)
    denom[denom == 0] = 1.0
    sel_norm = (sel - ch_min) / denom
    # make grid: treat each channel as separate image with 1 channel
    sel_norm = sel_norm.unsqueeze(1)  # [nch,1,Hf,Wf]
    grid = make_grid(sel_norm, nrow=min(8, nch), padding=pad, normalize=False)
    save_image(grid, path)


def save_discriminator_activations(epoch, D, tensors_dict, out_dir, max_ch=16):
    """
    Save activation maps from discriminator.
    - epoch: int
    - D: discriminator module
    - tensors_dict: dict name->tensor with shape [B,1,H,W] or [B,C,H,W] (we use only first sample)
      Example: {"real": good_center_tensor, "fake": pred_tensor}
    - out_dir: base output folder
    - max_ch: max channels to render per layer
    """
    os.makedirs(out_dir, exist_ok=True)
    epoch_dir = os.path.join(out_dir, f"epoch_{epoch:04d}")
    os.makedirs(epoch_dir, exist_ok=True)

    # Try fast path: D.features(x) exists and returns list of tensors
    def try_features(x):
        if hasattr(D, "features") and callable(getattr(D, "features")):
            try:
                return D.features(x)
            except Exception:
                return None
        return None

    # Fallback: collect activations via forward hooks on submodules (c1,c2,c3,c4 or first few conv blocks)
    def collect_with_hooks(x, max_layers=8):
        hooks = []
        acts = []

        # choose candidate modules: prefer named c1..c4 if present
        candidates = []
        for name in ("c1", "c2", "c3", "c4"):
            if hasattr(D, name):
                candidates.append(getattr(D, name))
        if not candidates:
            # fallback: take first few child modules
            for _, m in list(D.named_children())[:max_layers]:
                candidates.append(m)

        def make_hook(i):
            def hook(module, inp, out):
                # out might be tensor or tuple; prefer tensor
                if isinstance(out, tuple) or isinstance(out, list):
                    out_t = out[0]
                else:
                    out_t = out
                acts.append(out_t.detach())
            return hook

        for i, mod in enumerate(candidates):
            hooks.append(mod.register_forward_hook(make_hook(i)))

        # run a forward
        try:
            with torch.no_grad():
                _ = D(x)
        finally:
            for h in hooks:
                h.remove()
        return acts

    # For each named tensor (real/fake) run feature extraction + save
    for name, t in tensors_dict.items():
        if not torch.is_tensor(t):
            continue
        # ensure at least 4D tensor [B,C,H,W]
        tt = t
        if tt.dim() == 3:
            tt = tt.unsqueeze(1)  # [B,1,H,W]
        tt = tt.to(next(D.parameters()).device)
        # pick only first sample in batch to save
        tt0 = tt[:1]

        feats = try_features(tt0)
        if feats is None:
            feats = collect_with_hooks(tt0)

        if feats is None or len(feats) == 0:
            # nothing to save
            continue

        # save each layer's feature maps
        subdir = os.path.join(epoch_dir, name)
        os.makedirs(subdir, exist_ok=True)
        for li, f in enumerate(feats):
            # f might be shape [B,C,Hf,Wf] or [B,1,Hf,Wf] or [B,Hf,Wf]
            if not torch.is_tensor(f):
                continue
            # ensure proper shape
            if f.dim() == 3:
                f = f.unsqueeze(1)  # [B,1,Hf,Wf]
            if f.dim() == 4 and f.size(0) >= 1:
                path = os.path.join(subdir, f"layer_{li:02d}.png")
                _save_feature_map_grid(f, path, max_ch=max_ch)

def save_ckpt(state, path):
    _ensure_parent_dir(path)
    torch.save(state, path)

class SceneBalancedSampler(torch.utils.data.Sampler):
    """
    Sample indices in a scene-balanced way: pick indices from each scene
    in round-robin fashion, optionally shuffled inside each epoch.

    Usage:
      sampler = SceneBalancedSampler(dataset, num_samples=len(dataset), shuffle=True)
      DataLoader(..., sampler=sampler, shuffle=False)
    """
    def __init__(self, dataset, num_samples=None, shuffle=True):
        # dataset must expose .samples where each sample has 'scene_id' or 'scene' key;
        # fallback: infer scene_id from file path if dataset.samples contains 'path'
        self.dataset = dataset
        self.shuffle = bool(shuffle)
        self.num_samples = num_samples if num_samples is not None else len(dataset)

        # build mapping scene -> indices
        self.scene_to_indices = defaultdict(list)
        for idx in range(len(dataset)):
            sample = None
            try:
                sample = dataset.samples[idx]
            except Exception:
                # try to access via dataset[idx] but that might be heavy; assume dataset.samples exists
                raise RuntimeError("SceneBalancedSampler requires `dataset.samples` list of dicts.")
            # accept common keys
            scene_id = sample.get("scene_id") or sample.get("scene") or None
            if scene_id is None:
                # try to infer from 'path' or 'seq'
                path = sample.get("path") or (sample.get("seq")[0] if sample.get("seq") else None)
                if path is not None:
                    # naive inference: take parent folder name two levels up as scene
                    scene_id = os.path.normpath(path).split(os.sep)[-3] if isinstance(path, str) else str(path)
                else:
                    scene_id = "scene_default"
            self.scene_to_indices[scene_id].append(idx)

        self.scenes = list(self.scene_to_indices.keys())
        if len(self.scenes) == 0:
            raise RuntimeError("No scenes found for SceneBalancedSampler.")

    def __iter__(self):
        # Build a round-robin generator for this epoch
        per_scene_iters = {}
        for s, idxs in self.scene_to_indices.items():
            idxs_copy = list(idxs)
            if self.shuffle:
                random.shuffle(idxs_copy)
            per_scene_iters[s] = itertools.cycle(idxs_copy)

        # yield indices by cycling through scenes
        i = 0
        while i < self.num_samples:
            scene = self.scenes[i % len(self.scenes)]
            yield next(per_scene_iters[scene])
            i += 1

    def __len__(self):
        return self.num_samples
    
def psnr(pred, target, data_range=1.0, eps=1e-8):
    """
    pred, target: torch tensors, same shape [B,...], values assumed in [0,1].
    returns: per-sample PSNR (float) averaged across batch
    """
    mse = torch.mean((pred - target) ** 2, dim=list(range(1, pred.dim())))  # [B]
    # avoid div by zero
    mse = torch.clamp(mse, min=eps)
    ps = 10.0 * torch.log10((data_range ** 2) / mse)
    return ps.mean().item()


def _resolve_eval_cfg(cfg, eval_cfg_key="val"):
    base_cfg = deepcopy(cfg.get("val", {}) or {})
    if eval_cfg_key == "val":
        return base_cfg
    override_cfg = cfg.get(eval_cfg_key, {}) or {}
    if not isinstance(override_cfg, dict):
        return base_cfg

    merged_cfg = deepcopy(base_cfg)
    for key, value in override_cfg.items():
        if key == "tgc_eval":
            continue
        merged_cfg[key] = value

    base_tgc_cfg = deepcopy(base_cfg.get("tgc_eval", {}) or {})
    override_tgc_cfg = override_cfg.get("tgc_eval", {}) or {}
    if isinstance(override_tgc_cfg, dict):
        base_tgc_cfg.update(override_tgc_cfg)
    merged_cfg["tgc_eval"] = base_tgc_cfg
    return merged_cfg


def _resolve_eval_hist_bins(cfg, eval_cfg=None):
    resolved_cfg = (eval_cfg or {}) if isinstance(eval_cfg, dict) else {}
    if not resolved_cfg:
        resolved_cfg = _resolve_eval_cfg(cfg, "val")
    return max(8, int(resolved_cfg.get("eval_hist_bins", 64)))


def _resolve_eval_depth_bins(cfg, eval_cfg=None):
    resolved_cfg = (eval_cfg or {}) if isinstance(eval_cfg, dict) else {}
    if not resolved_cfg:
        resolved_cfg = _resolve_eval_cfg(cfg, "val")
    return max(2, int(resolved_cfg.get("eval_depth_bins", 8)))


def _resolve_eval_gain_profile_bins(cfg, eval_cfg=None):
    resolved_cfg = (eval_cfg or {}) if isinstance(eval_cfg, dict) else {}
    if not resolved_cfg:
        resolved_cfg = _resolve_eval_cfg(cfg, "val")
    train_cfg = cfg.get("train", {}) or {}
    fallback = int(train_cfg.get("degradation_gt_vis_profile_bins", 48))
    return max(8, int(resolved_cfg.get("eval_gain_profile_bins", fallback)))


def _resolve_anatomy_focus_mask(cfg, eval_cfg, bad_eval, good_eval, eval_mask, anatomy_eps):
    resolved_cfg = (eval_cfg or {}) if isinstance(eval_cfg, dict) else {}
    if not resolved_cfg:
        resolved_cfg = _resolve_eval_cfg(cfg, "val")

    anatomy_mask_mode = str(resolved_cfg.get("anatomy_mask_mode", "gradient_union")).strip().lower()
    if anatomy_mask_mode in ("", "default"):
        anatomy_mask_mode = "gradient_union"
    if anatomy_mask_mode not in ("gradient_union", "eval", "mask_only", "base", "none"):
        anatomy_mask_mode = "gradient_union"

    anatomy_edge_quantile = float(resolved_cfg.get("anatomy_edge_quantile", 0.75))
    anatomy_mask_dilate_kernel = int(resolved_cfg.get("anatomy_mask_dilate_kernel", 5))
    return anatomy_focus_mask(
        bad_eval,
        good_eval,
        mask=eval_mask,
        mode=anatomy_mask_mode,
        edge_quantile=anatomy_edge_quantile,
        dilate_kernel=anatomy_mask_dilate_kernel,
        eps=anatomy_eps,
    )


def _hist_wasserstein_from_values(vals_a, vals_b, bins=64):
    a = np.asarray(vals_a, dtype=np.float64).ravel()
    b = np.asarray(vals_b, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 8 or b.size < 8:
        return float("nan")
    a = np.clip(a, 0.0, 1.0)
    b = np.clip(b, 0.0, 1.0)
    bins = max(8, int(bins))
    ca, edges = np.histogram(a, bins=bins, range=(0.0, 1.0), density=False)
    cb, _ = np.histogram(b, bins=bins, range=(0.0, 1.0), density=False)
    pa = ca.astype(np.float64)
    pb = cb.astype(np.float64)
    pa = pa / (pa.sum() + 1e-8)
    pb = pb / (pb.sum() + 1e-8)
    centers = (edges[:-1] + edges[1:]) * 0.5
    return float(wasserstein_distance(centers, centers, pa, pb))


def _normalized_mutual_information_from_values(vals_a, vals_b, bins=64):
    a = np.asarray(vals_a, dtype=np.float64).ravel()
    b = np.asarray(vals_b, dtype=np.float64).ravel()
    good = np.isfinite(a) & np.isfinite(b)
    a = np.clip(a[good], 0.0, 1.0)
    b = np.clip(b[good], 0.0, 1.0)
    if a.size < 8 or b.size < 8:
        return float("nan")
    bins = max(8, int(bins))
    joint, _, _ = np.histogram2d(
        a,
        b,
        bins=bins,
        range=[[0.0, 1.0], [0.0, 1.0]],
        density=False,
    )
    pxy = joint.astype(np.float64)
    pxy = pxy / (pxy.sum() + 1e-8)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    pxpy = px @ py
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log((pxy[nz] + 1e-8) / (pxpy[nz] + 1e-8))))
    hx = -float(np.sum(px[px > 0] * np.log(px[px > 0] + 1e-8)))
    hy = -float(np.sum(py[py > 0] * np.log(py[py > 0] + 1e-8)))
    den = hx + hy
    if den <= 1e-8:
        return 1.0
    return float(max(0.0, min(1.0, (2.0 * mi) / den)))


def _resolve_eval_mask_and_depth(cfg, batch, bad_center, good_center, target_hw):
    """
    Resolve mask/depth for masked and depth-binned validation metrics.
    Priority: degradation GT mask -> curved cone mask -> full image mask.
    """
    geometry_mode = _resolve_tgc_geometry(cfg)
    if bad_center.shape[-2:] != target_hw:
        bad_ref = F.interpolate(bad_center, size=target_hw, mode="bilinear", align_corners=False)
    else:
        bad_ref = bad_center
    if good_center.shape[-2:] != target_hw:
        good_ref = F.interpolate(good_center, size=target_hw, mode="bilinear", align_corners=False)
    else:
        good_ref = good_center

    if geometry_mode == "curved":
        cone_meta, depth_meta, apex_meta = _extract_curved_metadata_from_batch(
            batch,
            good_ref.device,
            good_ref.dtype,
            target_hw,
        )
        cone_mask, depth_map = _compute_curved_geometry(
            cfg,
            bad_ref,
            good_ref,
            cone_mask=cone_meta,
            depth_map=depth_meta,
            apex_xy=apex_meta,
        )
        if cone_meta is not None:
            mask = cone_meta
        else:
            mask = cone_mask
    else:
        if "degrade_gt_mask" in batch:
            mask = _ensure_4d(batch["degrade_gt_mask"].to(good_ref.device, dtype=good_ref.dtype)).clamp(0.0, 1.0)
            if mask.shape[-2:] != target_hw:
                mask = F.interpolate(mask, size=target_hw, mode="nearest")
        else:
            mask = torch.ones_like(good_ref)
        b, _, h, w = good_ref.shape
        depth_map = _normalized_depth_map(b, h, w, good_ref.device, good_ref.dtype)
    return mask.clamp(0.0, 1.0), depth_map


def _masked_values_np(img_2d, mask_2d):
    vals = img_2d[mask_2d > 0.5].detach().float().cpu().numpy()
    return vals.reshape(-1)


def _depth_binned_hist_wd_from_maps(
    a_2d,
    b_2d,
    depth_2d,
    mask_2d,
    *,
    hist_bins=64,
    depth_bins=8,
):
    depth_bins = max(2, int(depth_bins))
    idx = (depth_2d.clamp(0.0, 1.0) * float(depth_bins - 1)).round().long()
    vals = []
    valid = mask_2d > 0.5
    for bi in range(depth_bins):
        sel = valid & (idx == bi)
        if int(sel.sum().item()) < 16:
            continue
        wd = _hist_wasserstein_from_values(
            a_2d[sel].detach().float().cpu().numpy(),
            b_2d[sel].detach().float().cpu().numpy(),
            bins=hist_bins,
        )
        if math.isfinite(wd):
            vals.append(float(wd))
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def _profile_corr_1d(a, b, eps=1e-6):
    a0 = a - a.mean()
    b0 = b - b.mean()
    num = (a0 * b0).sum()
    den = torch.sqrt((a0.pow(2).sum() * b0.pow(2).sum()).clamp(min=eps))
    return float((num / (den + eps)).item())


def _gain_profile_shape_metrics(cfg, gain_pred, gain_gt, gain_mask, depth_map=None, n_bins=48):
    """
    Compute profile-shape fidelity metrics for predicted correction gain.
    Returns dict with profile error/correlation/slope error/curvature error.
    """
    geometry_mode = _resolve_tgc_geometry(cfg)
    B = gain_pred.shape[0]
    prof_errs = []
    prof_corrs = []
    slope_errs = []
    curv_errs = []

    for b in range(B):
        mask2d = gain_mask[b, 0].clamp(0.0, 1.0)
        if float(mask2d.sum().item()) < 8.0:
            continue

        if geometry_mode == "curved" and depth_map is not None:
            prof_pred = _radial_profile_from_map(
                gain_pred[b, 0], depth_map[b, 0], mask2d, n_bins=n_bins
            )
            prof_gt = _radial_profile_from_map(
                gain_gt[b, 0], depth_map[b, 0], mask2d, n_bins=n_bins
            )
        else:
            row_den = mask2d.sum(dim=-1).clamp_min(1.0)
            prof_pred = (gain_pred[b, 0] * mask2d).sum(dim=-1) / row_den
            prof_gt = (gain_gt[b, 0] * mask2d).sum(dim=-1) / row_den

        prof_errs.append(float(torch.mean(torch.abs(prof_pred - prof_gt)).item()))
        prof_corrs.append(_profile_corr_1d(prof_pred, prof_gt))

        d_pred = prof_pred[1:] - prof_pred[:-1]
        d_gt = prof_gt[1:] - prof_gt[:-1]
        if d_pred.numel() > 0:
            slope_errs.append(float(torch.mean(torch.abs(d_pred - d_gt)).item()))

        dd_pred = d_pred[1:] - d_pred[:-1]
        dd_gt = d_gt[1:] - d_gt[:-1]
        if dd_pred.numel() > 0:
            curv_errs.append(float(torch.mean(torch.abs(dd_pred - dd_gt)).item()))

    def _mean_or_nan(items):
        if not items:
            return float("nan")
        return float(np.mean(items))

    return {
        "profile_err": _mean_or_nan(prof_errs),
        "profile_corr": _mean_or_nan(prof_corrs),
        "profile_slope_err": _mean_or_nan(slope_errs),
        "profile_curv_err": _mean_or_nan(curv_errs),
    }


def _depth_profile_normalized(x, eps=1e-6):
    """
    Build a normalized depth profile for TGC assessment.
    - Average over channels and lateral axis => per-depth intensity curve.
    - Smooth profile to emphasize low-frequency depth gain trend.
    - Normalize per sample to remove global brightness scale.
    """
    if x.dim() == 3:
        x = x.unsqueeze(1)
    if x.dim() != 4:
        raise RuntimeError(f"Expected [B,C,H,W] or [B,H,W], got {tuple(x.shape)}")

    # [B, H]
    prof = x.mean(dim=1).mean(dim=-1)

    # Smooth over depth to focus on gain trend (not speckle texture)
    h = prof.shape[-1]
    k = max(5, int(round(h * 0.08)))
    if k % 2 == 0:
        k += 1
    prof = F.avg_pool1d(prof.unsqueeze(1), kernel_size=k, stride=1, padding=k // 2).squeeze(1)

    # Normalize each sample profile by its mean
    prof = prof / (prof.mean(dim=1, keepdim=True) + eps)
    return prof


def tgc_profile_improvement(pred, bad, target, eps=1e-6):
    """
    TGC-specific metric for paired data.
    Returns:
      - improvement ratio: (err_bad - err_pred) / err_bad   (higher is better)
      - prediction profile error: L1(profile_pred, profile_target) (lower is better)
    """
    p_prof = _depth_profile_normalized(pred, eps=eps)
    b_prof = _depth_profile_normalized(bad, eps=eps)
    t_prof = _depth_profile_normalized(target, eps=eps)

    err_pred = torch.abs(p_prof - t_prof).mean(dim=1)  # [B]
    err_bad = torch.abs(b_prof - t_prof).mean(dim=1)   # [B]

    improvement = (err_bad - err_pred) / (err_bad + eps)
    return improvement.mean().item(), err_pred.mean().item()


def tgc_profile_correlation(pred, target, eps=1e-6):
    """
    Correlation between predicted and target depth profiles.
    Higher is better, robust to global scaling.
    """
    p_prof = _depth_profile_normalized(pred, eps=eps)
    t_prof = _depth_profile_normalized(target, eps=eps)

    p0 = p_prof - p_prof.mean(dim=1, keepdim=True)
    t0 = t_prof - t_prof.mean(dim=1, keepdim=True)
    num = (p0 * t0).sum(dim=1)
    den = torch.sqrt((p0.pow(2).sum(dim=1) * t0.pow(2).sum(dim=1)).clamp(min=eps))
    corr = num / (den + eps)
    return corr.mean().item()


def tgc_monotonicity_violation(pred, bad, eps=1e-6):
    """
    Monotonicity violation of estimated correction gain vs depth.
    We estimate gain profile as profile(pred) / profile(bad).
    Returns:
      - violation magnitude (mean ReLU(-d/dz gain))
      - violation rate (fraction of negative derivatives)
    Lower is better.
    """
    p_prof = _depth_profile_normalized(pred, eps=eps)
    b_prof = _depth_profile_normalized(bad, eps=eps)
    gain_prof = p_prof / (b_prof + eps)

    d_gain = gain_prof[:, 1:] - gain_prof[:, :-1]
    violation_mag = F.relu(-d_gain).mean(dim=1)
    violation_rate = (d_gain < 0).float().mean(dim=1)
    return violation_mag.mean().item(), violation_rate.mean().item()


def _zero_tensor_like(ref):
    return torch.tensor(0.0, device=ref.device, dtype=ref.dtype)


def _as_tensor(value, ref):
    if isinstance(value, torch.Tensor):
        return value.to(device=ref.device, dtype=ref.dtype)
    return torch.tensor(value, device=ref.device, dtype=ref.dtype)


def _build_generator_input(frames, bad_center, cfg=None):
    if frames.dim() != 5:
        raise RuntimeError(f"Expected frames as [B,T,C,H,W], got shape {tuple(frames.shape)}")
    frames_in = frames.clone()
    t = frames_in.shape[1]
    bad_center = _ensure_4d(bad_center).to(device=frames_in.device, dtype=frames_in.dtype)
    if bad_center.shape[-2:] != frames_in.shape[-2:]:
        bad_center = F.interpolate(
            bad_center, size=frames_in.shape[-2:], mode="bilinear", align_corners=False
        )
    frames_in[:, t // 2, :1] = bad_center[:, :1]

    expected_in_ch = _resolve_model_input_channels(cfg or {})
    missing_channels = expected_in_ch - int(frames_in.shape[2])
    if missing_channels == 1:
        b, _, _, h, w = frames_in.shape
        depth = _normalized_depth_map(b, h, w, frames_in.device, frames_in.dtype)
        depth_seq = depth.unsqueeze(1).expand(b, t, 1, h, w)
        frames_in = torch.cat([frames_in, depth_seq], dim=2)
    elif missing_channels > 1:
        raise RuntimeError(
            f"Cannot synthesize {missing_channels} extra input channels (expected={expected_in_ch}, "
            f"available={frames_in.shape[2]})."
        )

    if int(frames_in.shape[2]) != expected_in_ch:
        raise RuntimeError(
            f"Generator input channel mismatch: expected {expected_in_ch}, got {frames_in.shape[2]}. "
            "Check model.in_ch and model.use_depth_channel."
        )
    return frames_in, t


def _build_temporal_output_sequence(cfg, frames_in, enh_center, aux_dict):
    """
    Build a meaningful temporal output sequence for temporal regularization/evaluation.

    Modes:
      - gain_applied (default): if gain path is active, apply predicted gain to all input frames.
      - center_replace: replace only center frame with enhancement, keep neighboring input frames.
    """
    if frames_in.dim() != 5:
        raise RuntimeError(f"Expected frames_in [B,T,C,H,W], got {tuple(frames_in.shape)}")

    train_cfg = cfg.get("train", {}) or {}
    mode = str(train_cfg.get("temporal_sequence_mode", "gain_applied")).strip().lower()

    intensity_seq = frames_in[:, :, :1]
    b, t, _, h, w = intensity_seq.shape
    center = _ensure_4d(enh_center)
    if center.shape[-2:] != (h, w):
        center = F.interpolate(center, size=(h, w), mode="bilinear", align_corners=False)
    center = center.clamp(0.0, 1.0)

    use_gain_sequence = (
        mode == "gain_applied"
        and isinstance(aux_dict, dict)
        and torch.is_tensor(aux_dict.get("gain", None))
    )
    if use_gain_sequence:
        gain = _prepare_gain_map(cfg, aux_dict["gain"], (h, w))
        seq = [(intensity_seq[:, i] * gain).clamp(0.0, 1.0) for i in range(t)]
        return seq

    seq = [intensity_seq[:, i].clone() for i in range(t)]
    seq[t // 2] = center
    return seq


def _depth_profile_from_frame(frame_4d, kernel=9, eps=1e-6):
    """frame_4d: [B,1,H,W] -> normalized depth profile [B,H]."""
    x = _ensure_4d(frame_4d)
    prof = x.mean(dim=1).mean(dim=-1)  # [B,H]
    k = max(1, int(kernel))
    if k % 2 == 0:
        k += 1
    if k > 1:
        prof = F.avg_pool1d(prof.unsqueeze(1), kernel_size=k, stride=1, padding=k // 2).squeeze(1)
    prof = prof / (prof.mean(dim=1, keepdim=True) + eps)
    return prof


def _temporal_profile_consistency_loss(enh_seq, kernel=9):
    """
    Penalize frame-to-frame drift in low-frequency depth profiles.
    """
    if len(enh_seq) < 2:
        if len(enh_seq) == 0:
            return torch.tensor(0.0)
        ref = _ensure_4d(enh_seq[0])
        return torch.zeros((), device=ref.device, dtype=ref.dtype)

    profs = [_depth_profile_from_frame(f, kernel=kernel) for f in enh_seq]
    terms = [torch.abs(profs[i] - profs[i - 1]).mean() for i in range(1, len(profs))]
    return torch.stack(terms).mean() if terms else torch.zeros_like(_ensure_4d(enh_seq[0]).mean())


def _temporal_sequence_metrics(enh_seq, kernel=9):
    """
    Returns (TemporalSeqMAD, TemporalSeqProfileL1) as floats.
    """
    if len(enh_seq) < 2:
        return float("nan"), float("nan")

    mad_terms = []
    prof_terms = []
    prev = _ensure_4d(enh_seq[0])
    prev_prof = _depth_profile_from_frame(prev, kernel=kernel)
    for i in range(1, len(enh_seq)):
        cur = _ensure_4d(enh_seq[i])
        mad_terms.append(torch.abs(cur - prev).mean())
        cur_prof = _depth_profile_from_frame(cur, kernel=kernel)
        prof_terms.append(torch.abs(cur_prof - prev_prof).mean())
        prev = cur
        prev_prof = cur_prof

    seq_mad = torch.stack(mad_terms).mean().item() if mad_terms else float("nan")
    seq_prof = torch.stack(prof_terms).mean().item() if prof_terms else float("nan")
    return float(seq_mad), float(seq_prof)


def _run_discriminator_step(
    cfg,
    D,
    d_opt,
    good_center,
    enh_center,
    epoch,
    batch_idx,
    w_adv,
    label_flip_prob,
):
    d_loss = _zero_tensor_like(enh_center)
    d_steps = cfg["train"].get("d_steps", 1)
    if w_adv <= 0.0 or (batch_idx % d_steps != 0):
        return d_loss

    d_input_noise = cfg["train"].get("d_input_noise", 0.01)
    d_noise_anneal_epochs = cfg["train"].get("d_noise_anneal_epochs", 10)
    noise_scale = max(0.0, 1.0 - float(epoch) / max(1.0, float(d_noise_anneal_epochs)))
    noise_std = d_input_noise * noise_scale

    D.zero_grad(set_to_none=True)
    D_real_map = D(good_center + torch.randn_like(good_center) * noise_std)
    D_fake_map = D(enh_center.detach() + torch.randn_like(enh_center) * noise_std)

    if cfg["train"].get("debug", False):
        print(
            f"DEBUG D_real_map stats: min {D_real_map.min().item():.4f}, "
            f"max {D_real_map.max().item():.4f}, mean {D_real_map.mean().item():.4f}"
        )
        print(
            f"DEBUG D_fake_map stats: min {D_fake_map.min().item():.4f}, "
            f"max {D_fake_map.max().item():.4f}, mean {D_fake_map.mean().item():.4f}"
        )

    D_real_per_sample = D_real_map.view(D_real_map.size(0), -1).mean(dim=1)
    D_fake_per_sample = D_fake_map.view(D_fake_map.size(0), -1).mean(dim=1)

    real_label_val = 0.9
    fake_label_val = 0.0
    if random.random() < label_flip_prob:
        real_label_val, fake_label_val = fake_label_val, real_label_val

    d_loss = lsgan_d_loss(
        D_real_per_sample,
        D_fake_per_sample,
        real_label=real_label_val,
        fake_label=fake_label_val,
    )
    d_loss.backward()
    d_opt.step()
    return d_loss


def _loss_terms_to_scalars(terms):
    out = {}
    for name, value in terms.items():
        out[name] = value.item() if isinstance(value, torch.Tensor) else value
    return out


def _get_optimizer_lr(optimizer):
    if optimizer is None or not getattr(optimizer, "param_groups", None):
        return float("nan")
    lr = optimizer.param_groups[0].get("lr", float("nan"))
    return float(lr)


def _get_scheduler_lr(scheduler, fallback_optimizer=None):
    if scheduler is not None and hasattr(scheduler, "get_last_lr"):
        try:
            lrs = scheduler.get_last_lr()
            if lrs:
                return float(lrs[0])
        except Exception:
            pass
    if fallback_optimizer is not None:
        return _get_optimizer_lr(fallback_optimizer)
    return float("nan")


def _term_weight_hint(term_name):
    hints = {
        "g_l1": "train.l1_weight / loss.w_patch",
        "g_patch": "train.l1_weight / loss.w_patch",
        "g_ssim": "train.ssim_weight",
        "g_adv": "train.adv_weight",
        "g_adv_loss": "train.adv_weight",
        "g_fm": "train.fm_weight",
        "g_gc": "train.gc_weight / train.gc_input_weight",
        "g_gc_target": "train.gc_weight",
        "g_gc_input": "train.gc_input_weight",
        "g_perceptual": "loss.w_perceptual",
        "g_histogram": "loss.w_histogram",
        "g_gain": "train.gain_weight",
        "g_gain_tv": "train.gain_tv_weight * (train.gain_tv_lateral_weight/train.gain_tv_depth_weight)",
        "g_gain_monotonic": "train.gain_monotonic_weight",
        "g_gain_lap": "train.gain_lap_weight",
        "g_row_consistency": "train.gain_row_consistency_weight",
        "g_gain_depth_tv": "train.gain_depth_tv_weight",
        "g_gain_rowstd": "train.gain_row_std_weight",
        "g_edge": "train.edge_weight",
        "g_illum": "train.illum_tv_weight",
        "g_lr": "train.lowrank_reg_weight",
        "res_sup": "train.residual_supervise_weight",
        "res_mag": "train.residual_mag_weight",
        "res_tv": "train.residual_tv_weight",
        "g_illum_map": "train.illum_map_weight",
        "g_corrected_lowfreq": "train.illum_lowfreq_match_weight",
        "g_res_lowfreq": "train.residual_lowfreq_penalty",
        "g_scanline": "train.scanline_weight",
    }
    return hints.get(term_name)


def _top_loss_terms(terms_dict, top_k=6):
    numeric_terms = {}
    for name, value in terms_dict.items():
        if isinstance(value, (int, float)):
            fv = float(value)
            if math.isfinite(fv):
                numeric_terms[name] = fv

    if not numeric_terms:
        return [], None

    denom = sum(abs(v) for v in numeric_terms.values())
    denom = denom if denom > 0.0 else 1.0
    ordered = sorted(numeric_terms.items(), key=lambda kv: abs(kv[1]), reverse=True)

    formatted = []
    for name, value in ordered[:top_k]:
        ratio = abs(value) / denom
        weight_hint = _term_weight_hint(name)
        if weight_hint:
            formatted.append(f"{name}={value:.4f} ({ratio * 100.0:.0f}%, w:{weight_hint})")
        else:
            formatted.append(f"{name}={value:.4f} ({ratio * 100.0:.0f}%)")

    dom_name, dom_value = ordered[0]
    dom_ratio = abs(dom_value) / denom
    return formatted, (dom_name, dom_ratio)


def _loss_balance_hints(avg_terms, avg_d_loss, w_adv, dominant_term):
    hints = []

    if dominant_term is not None:
        dom_name, dom_ratio = dominant_term
        if dom_ratio >= 0.55:
            weight_hint = _term_weight_hint(dom_name)
            if weight_hint:
                hints.append(
                    f"`{dom_name}` dominates generator loss ({dom_ratio * 100.0:.0f}%). "
                    f"Consider lowering `{weight_hint}`."
                )
            else:
                hints.append(f"`{dom_name}` dominates generator loss ({dom_ratio * 100.0:.0f}%).")

    if w_adv > 0.0:
        adv_term = abs(float(avg_terms.get("g_adv", avg_terms.get("g_adv_loss", 0.0))))
        if avg_d_loss < 0.10:
            hints.append(
                "Discriminator loss is very low; D may be too strong. "
                "Try lower `train.lr_d`, fewer `train.d_steps`, or lower `train.adv_weight`."
            )
        elif avg_d_loss > 1.20:
            hints.append(
                "Discriminator loss is high; D may be too weak. "
                "Try higher `train.lr_d` or lower `train.adv_weight`."
            )
        if adv_term < 1e-4:
            hints.append(
                "Adversarial term is near zero; GAN signal is weak. "
                "If outputs look blurry, increase `train.adv_weight` slowly."
            )

    gain_reg = sum(
        abs(float(avg_terms.get(k, 0.0)))
        for k in (
            "g_gain_tv",
            "g_gain_monotonic",
            "g_gain_lap",
            "g_row_consistency",
            "g_gain_depth_tv",
            "g_gain_rowstd",
        )
    )
    recon = sum(
        abs(float(avg_terms.get(k, 0.0)))
        for k in ("g_l1", "g_patch", "g_ssim", "g_gc", "g_gc_target", "g_gc_input")
    )
    if gain_reg > 2.0 * max(recon, 1e-8):
        hints.append(
            "Gain regularization terms dominate reconstruction terms. "
            "Consider lowering one or more `train.gain_*` weights."
        )

    return hints[:3]


def _print_weight_snapshot(cfg):
    train_cfg = cfg.get("train", {})
    loss_cfg = cfg.get("loss", {})
    keys = [
        ("train.l1_weight", train_cfg.get("l1_weight")),
        ("train.ssim_weight", train_cfg.get("ssim_weight")),
        ("train.gc_weight", train_cfg.get("gc_weight")),
        ("train.gc_input_weight", train_cfg.get("gc_input_weight")),
        ("train.temporal_smooth_weight", train_cfg.get("temporal_smooth_weight")),
        ("train.temporal_profile_weight", train_cfg.get("temporal_profile_weight")),
        ("train.adv_weight", train_cfg.get("adv_weight")),
        ("train.fm_weight", train_cfg.get("fm_weight")),
        ("train.gain_weight", train_cfg.get("gain_weight")),
        ("train.gain_tv_weight", train_cfg.get("gain_tv_weight")),
        ("train.gain_tv_lateral_weight", train_cfg.get("gain_tv_lateral_weight")),
        ("train.gain_tv_depth_weight", train_cfg.get("gain_tv_depth_weight")),
        ("train.gain_monotonic_weight", train_cfg.get("gain_monotonic_weight")),
        ("train.gain_lap_weight", train_cfg.get("gain_lap_weight")),
        ("loss.w_patch", loss_cfg.get("w_patch")),
        ("loss.w_perceptual", loss_cfg.get("w_perceptual")),
        ("loss.w_histogram", loss_cfg.get("w_histogram")),
    ]
    chunks = [f"{k}={v}" for k, v in keys if v is not None]
    if chunks:
        print("Loss weight snapshot:")
        print("  " + " | ".join(chunks))


EPOCH_LOG_FIELDS = [
    "epoch",
    "model_type",
    "w_adv",
    "lr_g_start",
    "lr_g_end",
    "lr_d",
    "scheduler_metric",
    "scheduler_reduced",
    "train_total",
    "train_d_loss",
    "train_g_adv",
    "train_g_l1",
    "train_g_patch",
    "train_g_ssim",
    "train_g_gc",
    "train_g_fm",
    "train_g_t",
    "train_g_t_profile",
    "train_g_gain",
    "train_g_gain_tv",
    "train_g_gain_gt_mae",
    "train_g_row_consistency",
    "train_res_sup",
    "train_res_mag",
    "train_res_tv",
    "train_g_perceptual",
    "train_g_histogram",
    "val_L1",
    "val_PatchL1",
    "val_SSIM",
    "val_PSNR",
    "val_GradCorr",
    "val_Perceptual",
    "val_Histogram",
    "val_MaskedL1",
    "val_MaskedSSIM",
    "val_NMI",
    "val_AnatomyNMI",
    "val_AnatomyGradCorr",
    "val_AnatomyNMI_Input",
    "val_AnatomyNMI_Target",
    "val_AnatomyGradCorr_Input",
    "val_AnatomyGradCorr_Target",
    "val_AnatomyMaskCoverage",
    "val_HistWD",
    "val_HistWDImprove",
    "val_HistWDDepth",
    "val_HistWDDepthImprove",
    "val_TemporalSeqMAD",
    "val_TemporalSeqProfileL1",
    "val_TGCProfileErr",
    "val_TGCImprove",
    "val_TGCProfileCorr",
    "val_TGCMonoViolation",
    "val_TGCMonoViolationRate",
    "val_GainGT_MAE",
    "val_GainGT_RMSE",
    "val_GainGT_LogMAE",
    "val_GainGT_LogRMSE",
    "val_GainGT_ProfileErr",
    "val_GainGT_ProfileCorr",
    "val_GainGT_ProfileSlopeErr",
    "val_GainGT_ProfileCurvErr",
    "val_GainDelta_MAE",
    "val_TGCClip_U_cov",
    "val_TGCClip_log_slope",
    "val_TGCClip_dark_fraction",
    "val_TGCClip_ref_l1",
    "val_TGCClip_ref_hist_wasserstein",
    "val_TGCClip_ref_nmi",
    "val_TGCClip_ref_cwssim",
    "val_TGCClip_ref_hist_wasserstein_depth_mean",
    "val_TGCClip_ref_hist_wasserstein_depth_std",
    "val_TGCClip_temporal_profile_l1_mean",
    "val_TGCClip_temporal_mad_mean",
    "val_TGCClip_frame_count",
    "test_L1",
    "test_PatchL1",
    "test_SSIM",
    "test_PSNR",
    "test_GradCorr",
    "test_Perceptual",
    "test_Histogram",
    "test_MaskedL1",
    "test_MaskedSSIM",
    "test_NMI",
    "test_AnatomyNMI",
    "test_AnatomyGradCorr",
    "test_AnatomyNMI_Input",
    "test_AnatomyNMI_Target",
    "test_AnatomyGradCorr_Input",
    "test_AnatomyGradCorr_Target",
    "test_AnatomyMaskCoverage",
    "test_HistWD",
    "test_HistWDImprove",
    "test_HistWDDepth",
    "test_HistWDDepthImprove",
    "test_TemporalSeqMAD",
    "test_TemporalSeqProfileL1",
    "test_TGCProfileErr",
    "test_TGCImprove",
    "test_TGCProfileCorr",
    "test_TGCMonoViolation",
    "test_TGCMonoViolationRate",
    "test_InferenceTimeMs",
    "test_InferenceFPS",
]


def _clean_log_value(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    return value


def _build_epoch_log_row(
    epoch,
    model_type,
    w_adv,
    lr_g_start,
    lr_g_end,
    lr_d,
    losses_dict,
    metrics,
    test_metrics=None,
    scheduler_metric=None,
    scheduler_reduced=None,
):
    test_metrics = test_metrics or {}
    row = {k: None for k in EPOCH_LOG_FIELDS}
    row.update(
        {
            "epoch": int(epoch),
            "model_type": model_type,
            "w_adv": _clean_log_value(float(w_adv)),
            "lr_g_start": _clean_log_value(float(lr_g_start)),
            "lr_g_end": _clean_log_value(float(lr_g_end)),
            "lr_d": _clean_log_value(float(lr_d)),
            "scheduler_metric": _clean_log_value(
                float(scheduler_metric) if scheduler_metric is not None else None
            ),
            "scheduler_reduced": _clean_log_value(scheduler_reduced),
            "train_total": _clean_log_value(float(losses_dict.get("total", float("nan")))),
            "train_d_loss": _clean_log_value(float(losses_dict.get("d_loss", float("nan")))),
            "train_g_adv": _clean_log_value(
                float(losses_dict.get("g_adv", losses_dict.get("g_adv_loss", float("nan"))))
            ),
            "train_g_l1": _clean_log_value(float(losses_dict.get("g_l1", float("nan")))),
            "train_g_patch": _clean_log_value(float(losses_dict.get("g_patch", float("nan")))),
            "train_g_ssim": _clean_log_value(float(losses_dict.get("g_ssim", float("nan")))),
            "train_g_gc": _clean_log_value(
                float(
                    losses_dict.get(
                        "g_gc",
                        losses_dict.get("g_gc_target", float("nan"))
                        + losses_dict.get("g_gc_input", 0.0),
                    )
                )
            ),
            "train_g_fm": _clean_log_value(float(losses_dict.get("g_fm", float("nan")))),
            "train_g_t": _clean_log_value(float(losses_dict.get("g_t", float("nan")))),
            "train_g_t_profile": _clean_log_value(float(losses_dict.get("g_t_profile", float("nan")))),
            "train_g_gain": _clean_log_value(float(losses_dict.get("g_gain", float("nan")))),
            "train_g_gain_tv": _clean_log_value(float(losses_dict.get("g_gain_tv", float("nan")))),
            "train_g_gain_gt_mae": _clean_log_value(float(losses_dict.get("g_gain_gt_mae", float("nan")))),
            "train_g_row_consistency": _clean_log_value(
                float(losses_dict.get("g_row_consistency", float("nan")))
            ),
            "train_res_sup": _clean_log_value(float(losses_dict.get("res_sup", float("nan")))),
            "train_res_mag": _clean_log_value(float(losses_dict.get("res_mag", float("nan")))),
            "train_res_tv": _clean_log_value(float(losses_dict.get("res_tv", float("nan")))),
            "train_g_perceptual": _clean_log_value(float(losses_dict.get("g_perceptual", float("nan")))),
            "train_g_histogram": _clean_log_value(float(losses_dict.get("g_histogram", float("nan")))),
            "val_L1": _clean_log_value(float(metrics.get("L1", float("nan")))),
            "val_PatchL1": _clean_log_value(float(metrics.get("PatchL1", float("nan")))),
            "val_SSIM": _clean_log_value(float(metrics.get("SSIM", float("nan")))),
            "val_PSNR": _clean_log_value(float(metrics.get("PSNR", float("nan")))),
            "val_GradCorr": _clean_log_value(float(metrics.get("GradCorr", float("nan")))),
            "val_Perceptual": _clean_log_value(float(metrics.get("Perceptual", float("nan")))),
            "val_Histogram": _clean_log_value(float(metrics.get("Histogram", float("nan")))),
            "val_MaskedL1": _clean_log_value(float(metrics.get("MaskedL1", float("nan")))),
            "val_MaskedSSIM": _clean_log_value(float(metrics.get("MaskedSSIM", float("nan")))),
            "val_NMI": _clean_log_value(float(metrics.get("NMI", float("nan")))),
            "val_AnatomyNMI": _clean_log_value(float(metrics.get("AnatomyNMI", float("nan")))),
            "val_AnatomyGradCorr": _clean_log_value(float(metrics.get("AnatomyGradCorr", float("nan")))),
            "val_AnatomyNMI_Input": _clean_log_value(float(metrics.get("AnatomyNMI_Input", float("nan")))),
            "val_AnatomyNMI_Target": _clean_log_value(float(metrics.get("AnatomyNMI_Target", float("nan")))),
            "val_AnatomyGradCorr_Input": _clean_log_value(
                float(metrics.get("AnatomyGradCorr_Input", float("nan")))
            ),
            "val_AnatomyGradCorr_Target": _clean_log_value(
                float(metrics.get("AnatomyGradCorr_Target", float("nan")))
            ),
            "val_AnatomyMaskCoverage": _clean_log_value(
                float(metrics.get("AnatomyMaskCoverage", float("nan")))
            ),
            "val_HistWD": _clean_log_value(float(metrics.get("HistWD", float("nan")))),
            "val_HistWDImprove": _clean_log_value(float(metrics.get("HistWDImprove", float("nan")))),
            "val_HistWDDepth": _clean_log_value(float(metrics.get("HistWDDepth", float("nan")))),
            "val_HistWDDepthImprove": _clean_log_value(
                float(metrics.get("HistWDDepthImprove", float("nan")))
            ),
            "val_TemporalSeqMAD": _clean_log_value(float(metrics.get("TemporalSeqMAD", float("nan")))),
            "val_TemporalSeqProfileL1": _clean_log_value(
                float(metrics.get("TemporalSeqProfileL1", float("nan")))
            ),
            "val_TGCProfileErr": _clean_log_value(float(metrics.get("TGCProfileErr", float("nan")))),
            "val_TGCImprove": _clean_log_value(float(metrics.get("TGCImprove", float("nan")))),
            "val_TGCProfileCorr": _clean_log_value(float(metrics.get("TGCProfileCorr", float("nan")))),
            "val_TGCMonoViolation": _clean_log_value(float(metrics.get("TGCMonoViolation", float("nan")))),
            "val_TGCMonoViolationRate": _clean_log_value(
                float(metrics.get("TGCMonoViolationRate", float("nan")))
            ),
            "val_GainGT_MAE": _clean_log_value(float(metrics.get("GainGT_MAE", float("nan")))),
            "val_GainGT_RMSE": _clean_log_value(float(metrics.get("GainGT_RMSE", float("nan")))),
            "val_GainGT_LogMAE": _clean_log_value(float(metrics.get("GainGT_LogMAE", float("nan")))),
            "val_GainGT_LogRMSE": _clean_log_value(float(metrics.get("GainGT_LogRMSE", float("nan")))),
            "val_GainGT_ProfileErr": _clean_log_value(float(metrics.get("GainGT_ProfileErr", float("nan")))),
            "val_GainGT_ProfileCorr": _clean_log_value(float(metrics.get("GainGT_ProfileCorr", float("nan")))),
            "val_GainGT_ProfileSlopeErr": _clean_log_value(
                float(metrics.get("GainGT_ProfileSlopeErr", float("nan")))
            ),
            "val_GainGT_ProfileCurvErr": _clean_log_value(
                float(metrics.get("GainGT_ProfileCurvErr", float("nan")))
            ),
            "val_GainDelta_MAE": _clean_log_value(float(metrics.get("GainDelta_MAE", float("nan")))),
            "val_TGCClip_U_cov": _clean_log_value(float(metrics.get("TGCClip_U_cov", float("nan")))),
            "val_TGCClip_log_slope": _clean_log_value(float(metrics.get("TGCClip_log_slope", float("nan")))),
            "val_TGCClip_dark_fraction": _clean_log_value(float(metrics.get("TGCClip_dark_fraction", float("nan")))),
            "val_TGCClip_ref_l1": _clean_log_value(float(metrics.get("TGCClip_ref_l1", float("nan")))),
            "val_TGCClip_ref_hist_wasserstein": _clean_log_value(
                float(metrics.get("TGCClip_ref_hist_wasserstein", float("nan")))
            ),
            "val_TGCClip_ref_nmi": _clean_log_value(float(metrics.get("TGCClip_ref_nmi", float("nan")))),
            "val_TGCClip_ref_cwssim": _clean_log_value(float(metrics.get("TGCClip_ref_cwssim", float("nan")))),
            "val_TGCClip_ref_hist_wasserstein_depth_mean": _clean_log_value(
                float(metrics.get("TGCClip_ref_hist_wasserstein_depth_mean", float("nan")))
            ),
            "val_TGCClip_ref_hist_wasserstein_depth_std": _clean_log_value(
                float(metrics.get("TGCClip_ref_hist_wasserstein_depth_std", float("nan")))
            ),
            "val_TGCClip_temporal_profile_l1_mean": _clean_log_value(
                float(metrics.get("TGCClip_temporal_profile_l1_mean", float("nan")))
            ),
            "val_TGCClip_temporal_mad_mean": _clean_log_value(
                float(metrics.get("TGCClip_temporal_mad_mean", float("nan")))
            ),
            "val_TGCClip_frame_count": _clean_log_value(float(metrics.get("TGCClip_frame_count", float("nan")))),
            "test_L1": _clean_log_value(float(test_metrics.get("L1", float("nan")))),
            "test_PatchL1": _clean_log_value(float(test_metrics.get("PatchL1", float("nan")))),
            "test_SSIM": _clean_log_value(float(test_metrics.get("SSIM", float("nan")))),
            "test_PSNR": _clean_log_value(float(test_metrics.get("PSNR", float("nan")))),
            "test_GradCorr": _clean_log_value(float(test_metrics.get("GradCorr", float("nan")))),
            "test_Perceptual": _clean_log_value(float(test_metrics.get("Perceptual", float("nan")))),
            "test_Histogram": _clean_log_value(float(test_metrics.get("Histogram", float("nan")))),
            "test_MaskedL1": _clean_log_value(float(test_metrics.get("MaskedL1", float("nan")))),
            "test_MaskedSSIM": _clean_log_value(float(test_metrics.get("MaskedSSIM", float("nan")))),
            "test_NMI": _clean_log_value(float(test_metrics.get("NMI", float("nan")))),
            "test_AnatomyNMI": _clean_log_value(float(test_metrics.get("AnatomyNMI", float("nan")))),
            "test_AnatomyGradCorr": _clean_log_value(
                float(test_metrics.get("AnatomyGradCorr", float("nan")))
            ),
            "test_AnatomyNMI_Input": _clean_log_value(
                float(test_metrics.get("AnatomyNMI_Input", float("nan")))
            ),
            "test_AnatomyNMI_Target": _clean_log_value(
                float(test_metrics.get("AnatomyNMI_Target", float("nan")))
            ),
            "test_AnatomyGradCorr_Input": _clean_log_value(
                float(test_metrics.get("AnatomyGradCorr_Input", float("nan")))
            ),
            "test_AnatomyGradCorr_Target": _clean_log_value(
                float(test_metrics.get("AnatomyGradCorr_Target", float("nan")))
            ),
            "test_AnatomyMaskCoverage": _clean_log_value(
                float(test_metrics.get("AnatomyMaskCoverage", float("nan")))
            ),
            "test_HistWD": _clean_log_value(float(test_metrics.get("HistWD", float("nan")))),
            "test_HistWDImprove": _clean_log_value(float(test_metrics.get("HistWDImprove", float("nan")))),
            "test_HistWDDepth": _clean_log_value(float(test_metrics.get("HistWDDepth", float("nan")))),
            "test_HistWDDepthImprove": _clean_log_value(
                float(test_metrics.get("HistWDDepthImprove", float("nan")))
            ),
            "test_TemporalSeqMAD": _clean_log_value(float(test_metrics.get("TemporalSeqMAD", float("nan")))),
            "test_TemporalSeqProfileL1": _clean_log_value(
                float(test_metrics.get("TemporalSeqProfileL1", float("nan")))
            ),
            "test_TGCProfileErr": _clean_log_value(float(test_metrics.get("TGCProfileErr", float("nan")))),
            "test_TGCImprove": _clean_log_value(float(test_metrics.get("TGCImprove", float("nan")))),
            "test_TGCProfileCorr": _clean_log_value(float(test_metrics.get("TGCProfileCorr", float("nan")))),
            "test_TGCMonoViolation": _clean_log_value(
                float(test_metrics.get("TGCMonoViolation", float("nan")))
            ),
            "test_TGCMonoViolationRate": _clean_log_value(
                float(test_metrics.get("TGCMonoViolationRate", float("nan")))
            ),
            "test_InferenceTimeMs": _clean_log_value(float(test_metrics.get("InferenceTimeMs", float("nan")))),
            "test_InferenceFPS": _clean_log_value(float(test_metrics.get("InferenceFPS", float("nan")))),
        }
    )
    return row


def _append_epoch_logs(out_dir, row):
    csv_path = os.path.join(out_dir, "epoch_log.csv")
    jsonl_path = os.path.join(out_dir, "epoch_log.jsonl")

    csv_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=EPOCH_LOG_FIELDS)
        if not csv_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in EPOCH_LOG_FIELDS})

    with open(jsonl_path, "a", encoding="utf-8") as f_jsonl:
        f_jsonl.write(json.dumps({k: row.get(k) for k in EPOCH_LOG_FIELDS}, ensure_ascii=True) + "\n")


def _write_scalar_metrics(out_dir, filename_stem, metrics):
    clean = {}
    for key, value in sorted((metrics or {}).items()):
        clean[key] = _clean_log_value(value)

    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{filename_stem}.json")
    csv_path = os.path.join(out_dir, f"{filename_stem}.csv")

    with open(json_path, "w", encoding="utf-8") as f_json:
        json.dump(clean, f_json, indent=2, ensure_ascii=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(clean.keys()))
        writer.writeheader()
        writer.writerow(clean)

    return json_path, csv_path


def _write_inference_time_samples(out_dir, eval_name, rows):
    if not rows:
        return None

    tag = str(eval_name or "eval").strip().lower()
    tag = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in tag)
    tag = tag.strip("_") or "eval"
    csv_path = os.path.join(out_dir, f"inference_times_{tag}.csv")
    fieldnames = [
        "sample_index",
        "batch_index",
        "batch_size",
        "inference_time_ms",
        "eval_name",
        "model_type",
        "device",
        "run_dir",
    ]

    os.makedirs(out_dir, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    return csv_path


def _to_gray_2d_frame(frame):
    """
    Convert model output frame arrays to 2D grayscale float arrays.
    """
    arr = frame
    if hasattr(arr, "ndim") and arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[..., 0]
    return arr


def _compute_tgc_clip_eval_metrics(
    cfg,
    epoch,
    generated_frames,
    reference_frames,
    eval_cfg=None,
    eval_name="val",
    out_dir=None,
    epoch_tag=None,
):
    """
    Run clip-level TGC evaluation using the same pipeline as tgc_eval.py.
    Returns a dict of scalar metrics suitable for history logging/plotting.
    """
    resolved_eval_cfg = eval_cfg if isinstance(eval_cfg, dict) else _resolve_eval_cfg(cfg, "val")
    tgc_eval_cfg = resolved_eval_cfg.get("tgc_eval", {}) or {}
    enabled = bool(tgc_eval_cfg.get("enabled", resolved_eval_cfg.get("compute_tgc_eval_clip", False)))
    if not enabled or not generated_frames:
        return {}

    if (
        FrameOptions is None
        or evaluate_clip is None
        or save_clip_outputs is None
    ):
        print(f"[WARN] {eval_name}.tgc_eval.enabled is true but clip-level tgc_metrics APIs are unavailable.")
        return {}

    try:
        options = FrameOptions(
            dark_method=tgc_eval_cfg.get("dark_method", "otsu"),
            dark_min_area=int(tgc_eval_cfg.get("dark_min_area", 50)),
            n_median_rows=int(tgc_eval_cfg.get("n_median_rows", 1)),
            n_bands=int(tgc_eval_cfg.get("n_bands", 8)),
            levels=int(tgc_eval_cfg.get("levels", 32)),
            band_height=int(tgc_eval_cfg.get("band_height", 32)),
            hist_bins=int(tgc_eval_cfg.get("hist_bins", 64)),
            depth_bins=int(tgc_eval_cfg.get("depth_bins", 8)),
            compute_niqe=bool(tgc_eval_cfg.get("compute_niqe", False)),
            compute_brisque=bool(tgc_eval_cfg.get("compute_brisque", False)),
            cwssim_window_size=int(tgc_eval_cfg.get("cwssim_window_size", 7)),
            cwssim_scales=int(tgc_eval_cfg.get("cwssim_scales", 3)),
            cwssim_base_sigma=float(tgc_eval_cfg.get("cwssim_base_sigma", 1.2)),
            cwssim_k=float(tgc_eval_cfg.get("cwssim_k", 1e-6)),
        )

        default_options = FrameOptions()
        if _evaluate_clip_with_options is not None and options != default_options:
            df = _evaluate_clip_with_options(
                iter(generated_frames),
                reference_frames=iter(reference_frames) if reference_frames else None,
                options=options,
            )
        else:
            df = evaluate_clip(
                iter(generated_frames),
                reference_frames=iter(reference_frames) if reference_frames else None,
            )

        output_dir = out_dir or os.path.join(cfg["save"]["out_dir"], "tgc_eval")
        os.makedirs(output_dir, exist_ok=True)
        resolved_epoch_tag = str(epoch_tag).strip() if epoch_tag is not None else ""
        if not resolved_epoch_tag:
            resolved_epoch_tag = f"e{int(epoch):04d}" if epoch is not None else "latest"
        csv_path = os.path.join(output_dir, f"tgc_eval_{resolved_epoch_tag}.csv")
        json_path = os.path.join(output_dir, f"tgc_eval_{resolved_epoch_tag}.json")

        source_meta = {
            "epoch": int(epoch) if epoch is not None else None,
            "options": {
                "n_bands": options.n_bands,
                "levels": options.levels,
                "band_height": options.band_height,
                "n_median_rows": options.n_median_rows,
                "hist_bins": options.hist_bins,
                "depth_bins": options.depth_bins,
                "dark_method": options.dark_method,
                "dark_min_area": options.dark_min_area,
                "cwssim_window_size": options.cwssim_window_size,
                "cwssim_scales": options.cwssim_scales,
                "cwssim_base_sigma": options.cwssim_base_sigma,
                "cwssim_k": options.cwssim_k,
            },
        }

        summary = save_clip_outputs(
            df,
            csv_path,
            json_path,
            source_meta=source_meta,
            generated_frames=generated_frames,
            reference_frames=reference_frames if reference_frames else None,
            compute_fid=bool(tgc_eval_cfg.get("compute_fid", False)),
            compute_kid=bool(tgc_eval_cfg.get("compute_kid", False)),
            use_lpips=bool(tgc_eval_cfg.get("use_lpips", False)),
        )

        return _extract_tgc_clip_summary_metrics(summary, fallback_frame_count=len(generated_frames))
    except Exception as exc:
        print(f"[WARN] Failed clip-level TGC evaluation during {eval_name}: {exc}")
        return {}


def _extract_tgc_clip_summary_metrics(summary, fallback_frame_count=0):
    """
    Flatten clip-evaluation summary output into scalar metrics for logging/export.
    """
    out = {}
    if not isinstance(summary, dict):
        out["TGCClip_frame_count"] = float(fallback_frame_count)
        return out

    mean_metrics = summary.get("aggregate_mean", {}) if isinstance(summary, dict) else {}
    distribution = summary.get("distribution_metrics", {}) if isinstance(summary, dict) else {}
    temporal = summary.get("temporal_stability", {}) if isinstance(summary, dict) else {}
    clip_meta = summary.get("clip", {}) if isinstance(summary, dict) else {}

    scalar_map = {
        "TGCClip_U_cov": "U_cov",
        "TGCClip_U_skew": "U_skew",
        "TGCClip_log_slope": "log_slope",
        "TGCClip_U_low": "U_low",
        "TGCClip_enl_mean": "enl_mean",
        "TGCClip_glcm_contrast_mean": "glcm_contrast_mean",
        "TGCClip_glcm_homogeneity_mean": "glcm_homogeneity_mean",
        "TGCClip_glcm_energy_mean": "glcm_energy_mean",
        "TGCClip_glcm_entropy_mean": "glcm_entropy_mean",
        "TGCClip_niqe": "niqe",
        "TGCClip_brisque": "brisque",
        "TGCClip_tenengrad_mean": "tenengrad_mean",
        "TGCClip_gradient_energy_mean": "gradient_energy_mean",
        "TGCClip_global_contrast_std": "global_contrast_std",
        "TGCClip_speckle_contrast_mean": "speckle_contrast_mean",
        "TGCClip_dark_fraction": "dark_fraction",
        "TGCClip_ref_l1": "ref_l1",
        "TGCClip_ref_hist_wasserstein": "ref_hist_wasserstein",
        "TGCClip_ref_nmi": "ref_nmi",
        "TGCClip_ref_cwssim": "ref_cwssim",
        "TGCClip_ref_hist_wasserstein_depth_mean": "ref_hist_wasserstein_depth_mean",
        "TGCClip_ref_hist_wasserstein_depth_std": "ref_hist_wasserstein_depth_std",
    }
    for out_key, mean_key in scalar_map.items():
        val = mean_metrics.get(mean_key, None) if isinstance(mean_metrics, dict) else None
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            out[out_key] = float(val)

    if isinstance(distribution, dict):
        for src_key, out_key in (
            ("fid", "TGCClip_fid"),
            ("frechet_distance", "TGCClip_frechet_distance"),
            ("kid", "TGCClip_kid"),
            ("wasserstein_top_bottom_mean", "TGCClip_wasserstein_top_bottom_mean"),
        ):
            val = distribution.get(src_key, None)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                out[out_key] = float(val)

    if isinstance(temporal, dict):
        for src_key, out_key in (
            ("temporal_profile_l1_mean", "TGCClip_temporal_profile_l1_mean"),
            ("temporal_mad_mean", "TGCClip_temporal_mad_mean"),
            ("lpips_mean", "TGCClip_temporal_lpips_mean"),
        ):
            val = temporal.get(src_key, None)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                out[out_key] = float(val)

    frame_count = (
        clip_meta.get("frame_count", fallback_frame_count)
        if isinstance(clip_meta, dict)
        else fallback_frame_count
    )
    out["TGCClip_frame_count"] = float(frame_count)
    return out


def _compute_physics_generator_losses(
    cfg,
    D,
    enh_center,
    bad_center,
    good_center,
    aux_dict,
    w_adv,
    perceptual_loss_fn,
    gain_monotonic_w,
    gain_lap_w,
    gc_input_weight,
):
    zero = _zero_tensor_like(enh_center)

    mask = (good_center > 0.05).float()
    l1_diff = torch.abs(enh_center - good_center)
    g_l1_masked = (l1_diff * mask).mean() * cfg["train"]["l1_weight"]

    patch_size = cfg.get("loss", {}).get("patch_size", 64)
    g_l1_patch = patch_reconstruction_loss(enh_center, good_center, patch_size) * cfg.get("loss", {}).get("w_patch", 0.5)
    use_patch_loss = cfg.get("loss", {}).get("use_patch_loss", True)
    g_l1 = g_l1_patch if use_patch_loss else g_l1_masked

    g_gc_target = gradient_correlation_loss(enh_center, good_center) * cfg["train"]["gc_weight"]
    g_gc_input = gradient_correlation_loss(enh_center, bad_center) * gc_input_weight
    g_gc = g_gc_target + g_gc_input

    g_gain_tv = zero
    g_gain_monotonic = zero
    g_gain_lap = zero
    if "gain" in aux_dict:
        gain_map = aux_dict["gain"]
        dy = torch.abs(gain_map[:, :, 1:, :] - gain_map[:, :, :-1, :]).mean()
        dx = torch.abs(gain_map[:, :, :, 1:] - gain_map[:, :, :, :-1]).mean()
        g_gain_tv = (dx * 20.0 + dy * 1.0) * cfg["train"]["gain_tv_weight"]

        depth_diff = gain_map[:, :, 1:, :] - gain_map[:, :, :-1, :]
        g_gain_monotonic = F.relu(-depth_diff).mean() * gain_monotonic_w

        lap_kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=enh_center.device,
            dtype=gain_map.dtype,
        ).view(1, 1, 3, 3)
        gain_lap = F.conv2d(gain_map, lap_kernel, padding=1)
        g_gain_lap = gain_lap.abs().mean() * gain_lap_w

    g_adv_loss = zero
    if w_adv > 0.0:
        D_pred = D(enh_center)
        D_pred_val = D_pred.view(D_pred.size(0), -1).mean(dim=1)
        g_adv_loss = lsgan_g_loss(D_pred_val, real_label=0.9) * w_adv

    g_perceptual = zero
    if perceptual_loss_fn is not None and cfg.get("loss", {}).get("use_perceptual", True):
        g_perceptual = perceptual_loss_fn(enh_center, good_center) * cfg.get("loss", {}).get("w_perceptual", 0.1)

    g_histogram = zero
    if cfg.get("loss", {}).get("use_histogram", True):
        g_histogram = histogram_loss(enh_center, good_center) * cfg.get("loss", {}).get("w_histogram", 0.05)

    total = g_l1 + g_gc + g_gain_tv + g_gain_monotonic + g_gain_lap + g_adv_loss + g_perceptual + g_histogram
    terms = {
        "g_l1": g_l1,
        "g_gc": g_gc,
        "g_gain_tv": g_gain_tv,
        "g_gain_monotonic": g_gain_monotonic,
        "g_gain_lap": g_gain_lap,
        "g_adv_loss": g_adv_loss,
        "g_perceptual": g_perceptual,
        "g_histogram": g_histogram,
        "g_patch": g_l1_patch if use_patch_loss else zero,
    }
    return total, terms


def _compute_mask_norm(cfg, bad_center, good_center):
    eps = 1e-6
    if cfg.get("loss", {}).get("use_adaptive_mask", True):
        gx_bad, gy_bad = sobel_xy(bad_center)
        gx_good, gy_good = sobel_xy(good_center)
        grad_mag_bad = torch.sqrt(gx_bad**2 + gy_bad**2 + 1e-6)
        grad_mag_good = torch.sqrt(gx_good**2 + gy_good**2 + 1e-6)
        mask = torch.max(grad_mag_bad, grad_mag_good)
        mask_thresh = mask.quantile(0.3)
        mask = (mask > mask_thresh).float()

        dilate_kernel = cfg.get("loss", {}).get("mask_dilate_kernel", 5)
        if dilate_kernel > 0:
            mask = F.max_pool2d(mask, kernel_size=dilate_kernel, stride=1, padding=dilate_kernel // 2)
    else:
        rel = torch.abs(good_center - bad_center) / (torch.abs(bad_center) + eps)
        mask = rel.mean(dim=1, keepdim=True)
        mask_thresh = 0.01
        per_sample_max = mask.view(mask.size(0), -1).max(dim=1)[0].view(mask.size(0), 1, 1, 1)
        mask = torch.clamp((mask - mask_thresh) / (per_sample_max + 1e-8), 0.0, 1.0)

        widen_k = 7
        if widen_k > 1:
            mask = F.avg_pool2d(mask, kernel_size=widen_k, stride=1, padding=widen_k // 2)

    mask_mean = mask.mean(dim=[1, 2, 3], keepdim=True)
    return mask / (mask_mean + 1e-6)


def _resolve_odd_kernel(requested, fallback):
    return resolve_odd_kernel_shared(requested, fallback)


def _resolve_tgc_geometry(cfg):
    mode = str(cfg.get("train", {}).get("tgc_geometry", "linear")).strip().lower()
    return "curved" if mode == "curved" else "linear"


def _resolve_gain_tgc_bias(cfg):
    """
    Resolve geometry-aware gain-map prior strength.
    - linear probes: keep legacy row/depth TGC bias.
    - curved probes: default to no row-bias unless explicitly overridden.
    """
    train_cfg = cfg.get("train", {})
    geometry_mode = _resolve_tgc_geometry(cfg)

    if geometry_mode == "curved":
        if "gain_tgc_bias_curved" in train_cfg:
            return float(train_cfg.get("gain_tgc_bias_curved", 0.0))
        # Backward-compatibility guard: legacy gain_tgc_bias is usually linear-depth prior.
        legacy = float(train_cfg.get("gain_tgc_bias", 0.0))
        if legacy > 0.5:
            return 0.0
        return legacy

    if "gain_tgc_bias_linear" in train_cfg:
        return float(train_cfg.get("gain_tgc_bias_linear", 0.995))
    return float(train_cfg.get("gain_tgc_bias", 0.995))


def _extract_degradation_gt_from_batch(batch, device, cfg=None):
    map_keys = ("degrade_gt_gain", "degrade_gt_delta", "degrade_gt_mask", "degrade_gt_depth")
    out = {}
    for key in map_keys:
        if key in batch:
            out[key] = _ensure_4d(batch[key].to(device))
    if "degrade_gt_apex_xy" in batch:
        apex = _extract_apex_xy_from_batch(batch, device, out.get("degrade_gt_gain", torch.zeros(1, device=device)).dtype)
        if apex is not None:
            out["degrade_gt_apex_xy"] = apex
    if "degrade_gt_gain" not in out:
        return None
    if cfg is not None:
        out["degrade_gt_gain"] = _gt_gain_to_correction_target(cfg, out["degrade_gt_gain"])
    if "degrade_gt_mask" in out:
        out["degrade_gt_mask"] = out["degrade_gt_mask"].clamp(0.0, 1.0)
    if "degrade_gt_depth" in out:
        out["degrade_gt_depth"] = out["degrade_gt_depth"].clamp(0.0, 1.0)
    return out


def _build_curved_content_mask(cfg, bad_center, good_center):
    """
    Build a robust content mask that excludes black corner regions of sector scans.
    """
    train_cfg = cfg.get("train", {})
    return build_curved_content_mask_shared(
        bad_center,
        good_center,
        quantile=float(train_cfg.get("curved_mask_quantile", 0.08)),
        smooth_kernel=int(train_cfg.get("curved_mask_smooth_kernel", 7)),
        min_threshold=float(train_cfg.get("curved_mask_min_threshold", 1.0 / 255.0)),
        dilate_kernel=int(train_cfg.get("curved_mask_dilate_kernel", 5)),
        erode_kernel=int(train_cfg.get("curved_mask_erode_kernel", 3)),
    )


def _build_curved_depth_map(cone_mask, apex_xy=None):
    """
    Build normalized radial-depth map (0 near probe apex, 1 at deepest cone pixels).
    """
    depth, _ = build_curved_depth_map_shared(cone_mask, apex_xy=apex_xy)
    return depth


def _compute_curved_geometry(cfg, bad_center, good_center, cone_mask=None, depth_map=None, apex_xy=None):
    train_cfg = cfg.get("train", {})
    cmask, dmap, _ = compute_curved_geometry_shared(
        bad_center,
        good_center,
        cone_mask=cone_mask,
        depth_map=depth_map,
        apex_xy=apex_xy,
        quantile=float(train_cfg.get("curved_mask_quantile", 0.08)),
        smooth_kernel=int(train_cfg.get("curved_mask_smooth_kernel", 7)),
        min_threshold=float(train_cfg.get("curved_mask_min_threshold", 1.0 / 255.0)),
        dilate_kernel=int(train_cfg.get("curved_mask_dilate_kernel", 5)),
        erode_kernel=int(train_cfg.get("curved_mask_erode_kernel", 3)),
    )
    return cmask, dmap


def _radial_profile_from_map(map_2d, depth_2d, mask_2d, n_bins, eps=1e-6):
    return radial_profile_from_map_shared(
        map_2d,
        depth_2d,
        mask_2d,
        n_bins=int(n_bins),
    )


def _reproject_radial_profile(profile, depth_2d):
    return reproject_radial_profile_shared(profile, depth_2d)


def _build_gain_supervision_target(cfg, bad_center, good_center, eps=1e-6, geometry_cache=None):
    """
    Build a low-frequency gain target to avoid teaching the gain head to copy
    speckle/anatomy texture (source of leopard-like artifacts).
    """
    train_cfg = cfg.get("train", {})
    H, W = good_center.shape[-2:]

    # Spatial low-pass before ratio; default adapts to image size.
    k_default = max(3, min(H, W) // 16)
    k_lp = _resolve_odd_kernel(train_cfg.get("gain_target_lowpass_kernel", k_default), k_default)
    if k_lp > 1:
        good_ref = F.avg_pool2d(good_center, kernel_size=k_lp, stride=1, padding=k_lp // 2)
        bad_ref = F.avg_pool2d(bad_center, kernel_size=k_lp, stride=1, padding=k_lp // 2)
    else:
        good_ref = good_center
        bad_ref = bad_center

    gain_target = (good_ref / (bad_ref + eps)).clamp(min=0.0, max=10.0)

    geometry_mode = _resolve_tgc_geometry(cfg)
    depth_blend = float(train_cfg.get("gain_target_depth_blend", 0.9))
    depth_blend = min(1.0, max(0.0, depth_blend))
    if geometry_mode == "curved":
        if geometry_cache is None:
            cone_mask, depth_map = _compute_curved_geometry(cfg, bad_center, good_center)
        else:
            cone_mask, depth_map = geometry_cache
        n_bins = int(train_cfg.get("gain_target_radial_bins", max(16, min(128, H))))
        radial_target = torch.empty_like(gain_target)
        for b in range(gain_target.size(0)):
            prof = _radial_profile_from_map(
                gain_target[b, 0],
                depth_map[b, 0],
                cone_mask[b, 0],
                n_bins=n_bins,
            )
            radial_target[b, 0] = _reproject_radial_profile(prof, depth_map[b, 0])
        if depth_blend > 0.0:
            gain_target = depth_blend * radial_target + (1.0 - depth_blend) * gain_target
    else:
        # Linear-probe behavior (existing path): depth is image Y.
        if depth_blend > 0.0:
            gain_depth = gain_target.mean(dim=-1, keepdim=True)
            gain_target = depth_blend * gain_depth.expand_as(gain_target) + (1.0 - depth_blend) * gain_target

    gain_min = float(train_cfg.get("gain_min", 0.6))
    gain_max = float(train_cfg.get("gain_max", 1.6))
    if gain_min > gain_max:
        gain_min, gain_max = gain_max, gain_min
    return gain_target.clamp(min=gain_min, max=gain_max)


def _compute_reconstruction_and_gain_losses(
    cfg,
    enh_center,
    bad_center,
    good_center,
    aux_dict,
    mask_norm,
    degradation_gt=None,
):
    zero = _zero_tensor_like(enh_center)
    l1_w = cfg["train"]["l1_weight"]
    ssim_w = cfg["train"]["ssim_weight"]
    intensity_only = cfg["train"].get("intensity_only", False)
    gain_w = cfg["train"].get("gain_weight", 1.0)
    gain_tv_w = cfg["train"].get("gain_tv_weight", 0.1)
    gain_tv_lateral_w = max(float(cfg["train"].get("gain_tv_lateral_weight", 1.0)), 0.0)
    gain_tv_depth_w = max(float(cfg["train"].get("gain_tv_depth_weight", 1.0)), 0.0)
    gain_masked = cfg["train"].get("gain_masked", True)
    eps = 1e-6

    geometry_mode = _resolve_tgc_geometry(cfg)
    use_degradation_gt = bool(cfg.get("train", {}).get("use_degradation_gt", False))
    use_gt_mask_weighting = _use_degradation_gt_mask_weighting(cfg)
    has_gt_target = (
        use_degradation_gt
        and degradation_gt is not None
        and ("degrade_gt_gain" in degradation_gt)
    )

    if intensity_only and ("gain" in aux_dict):
        gain_pred = aux_dict["gain"]
        geometry_cache = None
        cone_mask = None
        depth_map = None
        meta_mask = degradation_gt.get("degrade_gt_mask") if degradation_gt is not None else None
        meta_depth = degradation_gt.get("degrade_gt_depth") if degradation_gt is not None else None
        meta_apex = degradation_gt.get("degrade_gt_apex_xy") if degradation_gt is not None else None
        if geometry_mode == "curved":
            cone_mask, depth_map = _compute_curved_geometry(
                cfg,
                bad_center,
                good_center,
                cone_mask=meta_mask,
                depth_map=meta_depth,
                apex_xy=meta_apex,
            )
            geometry_cache = (cone_mask, depth_map)

        if has_gt_target:
            gain_min = float(cfg.get("train", {}).get("gain_min", 0.6))
            gain_max = float(cfg.get("train", {}).get("gain_max", 1.6))
            if gain_min > gain_max:
                gain_min, gain_max = gain_max, gain_min
            gain_target = degradation_gt["degrade_gt_gain"].clamp(min=gain_min, max=gain_max)
            gt_mask = degradation_gt.get("degrade_gt_mask") if use_gt_mask_weighting else None
        else:
            gain_target = _build_gain_supervision_target(
                cfg, bad_center, good_center, eps=eps, geometry_cache=geometry_cache
            )
            gt_mask = None

        if has_gt_target:
            if geometry_mode == "curved":
                weight = cone_mask
            else:
                weight = torch.ones_like(gain_target)
            if gain_masked:
                weight = weight * mask_norm
            if gt_mask is not None:
                weight = weight * gt_mask
            den = weight.sum().clamp_min(1.0)
            g_gain = ((torch.abs(gain_pred - gain_target) * weight).sum() / den) * gain_w
        elif gain_masked:
            if geometry_mode == "curved":
                weight = mask_norm * cone_mask
            else:
                weight = mask_norm
            g_gain = (torch.abs(gain_pred - gain_target) * weight).mean() * gain_w
        else:
            g_gain = torch.nn.functional.l1_loss(gain_pred, gain_target) * gain_w

        if geometry_mode == "curved":
            gx, gy = sobel_xy(gain_pred)
            dmx, dmy = sobel_xy(depth_map)
            norm = torch.sqrt(dmx**2 + dmy**2 + 1e-6)
            rx = dmx / norm
            ry = dmy / norm
            tx = -ry
            ty = rx

            grad_r = gx * rx + gy * ry
            grad_t = gx * tx + gy * ty
            weight = cone_mask
            num = ((grad_t.abs() * gain_tv_lateral_w + grad_r.abs() * gain_tv_depth_w) * weight).sum()
            den = weight.sum().clamp_min(1.0)
            g_gain_tv = (num / den) * gain_tv_w
        else:
            # TGC prior for linear probes: suppress lateral oscillations more than depth-wise changes.
            dx = torch.abs(gain_pred[:, :, :, 1:] - gain_pred[:, :, :, :-1]).mean()
            dy = torch.abs(gain_pred[:, :, 1:, :] - gain_pred[:, :, :-1, :]).mean()
            g_gain_tv = (dx * gain_tv_lateral_w + dy * gain_tv_depth_w) * gain_tv_w

        patch_size = cfg.get("loss", {}).get("patch_size", 64)
        g_l1 = patch_reconstruction_loss(enh_center, good_center, patch_size) * l1_w
        g_ssim = ssim_loss(enh_center, good_center) * ssim_w
    else:
        patch_size = cfg.get("loss", {}).get("patch_size", 64)
        g_l1 = patch_reconstruction_loss(enh_center, good_center, patch_size) * l1_w
        g_ssim = ssim_loss(enh_center, good_center) * ssim_w
        g_gain = zero
        g_gain_tv = zero

    return g_l1, g_ssim, g_gain, g_gain_tv


def _compute_illumination_losses(cfg, enh_center, bad_center, good_center, aux_dict):
    zero = _zero_tensor_like(enh_center)
    edge_w = cfg["train"]["edge_weight"]
    illum_tv_w = cfg["train"]["illum_tv_weight"]
    illum_lat_w = cfg["train"]["illum_lateral_weight"]
    lr_w = cfg["train"]["lowrank_reg_weight"]

    g_edge_pred = gradient_correlation_loss(enh_center, good_center) * (edge_w * 10.0)
    g_edge = zero
    g_illum = zero
    g_lr = zero

    # In gain-routed mode, illumination/lowrank branches are auxiliary only.
    if _gain_mode_active(cfg, aux_dict):
        return g_edge_pred, g_edge, g_illum, g_lr

    if "reflectance" in aux_dict and "illum" in aux_dict and "lowrank" in aux_dict:
        g_edge = robust_edge_consistency(aux_dict["reflectance"], bad_center, good_center) * edge_w
        illum_pred = aux_dict["illum"]
        lowrank_pred = aux_dict["lowrank"]

        if illum_pred.shape[-2:] != good_center.shape[-2:]:
            illum_pred = F.interpolate(illum_pred, size=good_center.shape[-2:], mode="bilinear", align_corners=False)
        if lowrank_pred.shape[-2:] != good_center.shape[-2:]:
            lowrank_pred = F.interpolate(lowrank_pred, size=good_center.shape[-2:], mode="bilinear", align_corners=False)

        depth_profile = illum_pred.mean(dim=-1, keepdim=True)
        k_v = max(3, min(good_center.shape[-2] // 12, 17))
        if k_v % 2 == 0:
            k_v += 1
        depth_profile_smooth = F.avg_pool2d(depth_profile, kernel_size=(k_v, 1), stride=1, padding=(k_v // 2, 0))

        lateral_residual = illum_pred - depth_profile_smooth
        g_separable = lateral_residual.abs().mean() * cfg["train"].get("illum_separable_weight", 40.0)

        dy = torch.abs(depth_profile_smooth[:, :, 1:, :] - depth_profile_smooth[:, :, :-1, :]).mean()
        g_depth_tv = dy * cfg["train"].get("illum_depth_tv_weight", 20.0)
        depth_diff = depth_profile_smooth[:, :, 1:, :] - depth_profile_smooth[:, :, :-1, :]
        g_depth_monotonic = F.relu(-depth_diff).mean() * cfg["train"].get("illum_monotonic_weight", 20.0)

        k_lp_corr = max(3, min(good_center.shape[-2] // 8, 31))
        if k_lp_corr % 2 == 0:
            k_lp_corr += 1

        def lowpass_v(x):
            return F.avg_pool2d(x, kernel_size=(k_lp_corr, 1), stride=1, padding=(k_lp_corr // 2, 0))

        corrected_mult = (bad_center / (illum_pred * lowrank_pred).clamp(min=1e-6)) * aux_dict.get(
            "reflectance", torch.ones_like(bad_center)
        )
        g_rowmatch = F.l1_loss(lowpass_v(corrected_mult), lowpass_v(good_center)) * cfg["train"].get("rowmatch_weight", 100.0)

        g_illum = illumination_smoothness(illum_pred, lateral_weight=illum_lat_w) * illum_tv_w
        g_lr = lowrank_reg(lowrank_pred) * lr_w
        g_illum = g_illum + g_separable + g_depth_tv + g_depth_monotonic + g_rowmatch

    return g_edge_pred, g_edge, g_illum, g_lr


def _compute_residual_losses(cfg, enh_center, bad_center, good_center, aux_dict, mask_norm):
    zero = _zero_tensor_like(enh_center)
    if _gain_mode_active(cfg, aux_dict):
        return None, zero, zero, zero

    residual = aux_dict.get("residual", aux_dict.get("res", None))
    res_sup = zero
    res_mag = zero
    res_tv = zero

    if residual is not None:
        if residual.dim() == 4 and residual.shape[1] != enh_center.shape[1] and residual.shape[1] > 1:
            residual = residual[:, :1, ...]
        r_target = (good_center - bad_center).detach()
        if residual.shape == r_target.shape:
            res_sup = (torch.abs(residual - r_target) * mask_norm).mean() * cfg["train"].get(
                "residual_supervise_weight",
                cfg.get("loss", {}).get("w_residual_supervised", 0.5),
            )
            res_mag = residual.abs().mean() * cfg["train"].get(
                "residual_mag_weight",
                cfg.get("loss", {}).get("w_residual_mag", 0.01),
            )
            res_tv_w = cfg["train"].get("residual_tv_weight", cfg.get("loss", {}).get("w_residual_tv", 0.0))
            if res_tv_w > 0.0:
                res_tv = illumination_smoothness(residual, lateral_weight=1.0) * res_tv_w
        else:
            residual = None

    return residual, res_sup, res_mag, res_tv


def _compute_lowfreq_losses(cfg, enh_center, bad_center, good_center, aux_dict, residual):
    zero = _zero_tensor_like(enh_center)
    g_illum_map = zero
    g_res_lowfreq = zero
    g_corrected_lowfreq = zero
    eps = 1e-6

    if _gain_mode_active(cfg, aux_dict):
        return g_illum_map, g_corrected_lowfreq, g_res_lowfreq

    if "illum" in aux_dict and "lowrank" in aux_dict:
        illum_pred = aux_dict["illum"]
        lowrank_pred = aux_dict["lowrank"]
        if illum_pred.shape[-2:] != good_center.shape[-2:]:
            illum_pred = F.interpolate(illum_pred, size=good_center.shape[-2:], mode="bilinear", align_corners=False)
        if lowrank_pred.shape[-2:] != good_center.shape[-2:]:
            lowrank_pred = F.interpolate(lowrank_pred, size=good_center.shape[-2:], mode="bilinear", align_corners=False)

        denom_pred = (illum_pred * lowrank_pred).clamp(min=eps)
        k_lp = max(3, min(good_center.shape[-2], good_center.shape[-1]) // 8)
        if k_lp % 2 == 0:
            k_lp += 1

        def _lowpass(x):
            return F.avg_pool2d(x, kernel_size=k_lp, stride=1, padding=k_lp // 2)

        target_gain = (bad_center + eps) / (good_center + eps)
        gain_lp_pred = _lowpass(denom_pred)
        gain_lp_target = _lowpass(target_gain)
        illum_map_w = cfg["train"].get("illum_map_weight", cfg.get("loss", {}).get("w_illum_map", 50.0))
        g_illum_map = torch.nn.functional.l1_loss(gain_lp_pred, gain_lp_target) * illum_map_w

        reflect_pred = aux_dict.get("reflectance", None)
        if reflect_pred is None:
            reflect_pred = torch.ones_like(bad_center)
        if reflect_pred.shape[-2:] != good_center.shape[-2:]:
            reflect_pred = F.interpolate(reflect_pred, size=good_center.shape[-2:], mode="bilinear", align_corners=False)
        corrected_mult_pred = (bad_center / denom_pred) * reflect_pred
        corr_lp_w = cfg["train"].get(
            "illum_lowfreq_match_weight",
            cfg.get("loss", {}).get("w_illum_lowfreq_match", 50.0),
        )
        g_corrected_lowfreq = torch.nn.functional.l1_loss(_lowpass(corrected_mult_pred), _lowpass(good_center)) * corr_lp_w

    if residual is not None:
        res_up = residual
        if residual.shape[-2:] != good_center.shape[-2:]:
            res_up = F.interpolate(residual, size=good_center.shape[-2:], mode="bilinear", align_corners=False)
        k_lp_res = max(3, min(good_center.shape[-2], good_center.shape[-1]) // 8)
        if k_lp_res % 2 == 0:
            k_lp_res += 1
        res_low = F.avg_pool2d(res_up, kernel_size=k_lp_res, stride=1, padding=k_lp_res // 2)
        res_low_w = cfg["train"].get("residual_lowfreq_penalty", cfg.get("loss", {}).get("w_residual_lowfreq", 5.0))
        g_res_lowfreq = res_low.abs().mean() * res_low_w

    return g_illum_map, g_corrected_lowfreq, g_res_lowfreq


def _compute_feature_matching_loss(cfg, D, enh_center, good_center):
    zero = _zero_tensor_like(enh_center)
    try:
        feat_real = D.features(good_center)
        feat_fake = D.features(enh_center)
        fm_loss = zero
        total_w = 0.0
        layer_weights = cfg.get("train", {}).get("fm_layer_weights", None)

        for idx, (fr, ff) in enumerate(zip(feat_real, feat_fake)):
            target = fr.detach()
            pred = ff
            if pred.shape[-2:] != target.shape[-2:]:
                pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)

            if isinstance(layer_weights, (list, tuple)) and idx < len(layer_weights):
                w_i = float(layer_weights[idx])
            else:
                w_i = 1.0
            if w_i <= 0.0:
                continue

            fm_loss = fm_loss + (torch.nn.functional.l1_loss(pred, target) * w_i)
            total_w += w_i

        if total_w > 0.0:
            fm_loss = fm_loss / total_w

        fm_w = cfg["train"].get("fm_weight", cfg.get("loss", {}).get("w_fm", 5.0))
        return fm_loss * fm_w
    except Exception:
        return zero


def _debug_gain_outputs(cfg, aux_dict, epoch, batch_idx):
    if not (cfg["train"].get("debug_gain", False) and ("gain" in aux_dict)):
        return

    g = aux_dict["gain"].detach()
    gm = g.mean().item()
    gmin = g.min().item()
    gmax = g.max().item()
    gstd = g.std().item()
    print(f"[DEBUG GAIN] mean={gm:.4f}, min={gmin:.4f}, max={gmax:.4f}, std={gstd:.6f}")

    row_mean = g.mean(dim=-1).squeeze(1)
    row_std = g.std(dim=-1).squeeze(1)
    print(f"[DEBUG GAIN ROW] mean per-row mean {row_mean.mean().item():.4f}, mean per-row std {row_std.mean().item():.6f}")

    import numpy as np
    import imageio

    debug_dir = os.path.join(cfg["save"]["out_dir"], "debug_gain")
    os.makedirs(debug_dir, exist_ok=True)
    nm = row_mean[0].cpu().numpy()
    ns = row_std[0].cpu().numpy()
    np.savetxt(os.path.join(debug_dir, f"gain_row_mean_epoch{epoch}_batch{batch_idx}.csv"), nm, delimiter=",")
    np.savetxt(os.path.join(debug_dir, f"gain_row_std_epoch{epoch}_batch{batch_idx}.csv"), ns, delimiter=",")

    g_vis = _normalize_gain_for_vis(cfg, g[:1])[0, 0].cpu().numpy()
    img = (g_vis * 255.0).clip(0, 255).astype(np.uint8)
    imageio.imwrite(os.path.join(debug_dir, f"gain_epoch{epoch}_batch{batch_idx}.png"), img)


def _compute_nonphysics_generator_losses(
    cfg,
    D,
    enh_center,
    bad_center,
    good_center,
    identity,
    aux_dict,
    enh_seq,
    w_adv,
    perceptual_loss_fn,
    gain_monotonic_w,
    gain_lap_w,
    epoch,
    batch_idx,
    degradation_gt=None,
):
    zero = _zero_tensor_like(enh_center)
    id_w = cfg["train"]["identity_weight"]
    t_w = cfg["train"]["temporal_smooth_weight"]

    g_adv = zero
    if w_adv > 0.0:
        D_pred_map = D(enh_center)
        D_pred_per_sample = D_pred_map.view(D_pred_map.size(0), -1).mean(dim=1)
        g_adv = lsgan_g_loss(D_pred_per_sample, real_label=0.9) * w_adv

    mask_norm = _compute_mask_norm(cfg, bad_center, good_center)
    g_l1, g_ssim, g_gain, g_gain_tv = _compute_reconstruction_and_gain_losses(
        cfg, enh_center, bad_center, good_center, aux_dict, mask_norm, degradation_gt=degradation_gt
    )
    g_edge_pred, g_edge, g_illum, g_lr = _compute_illumination_losses(
        cfg, enh_center, bad_center, good_center, aux_dict
    )
    residual, res_sup, res_mag, res_tv = _compute_residual_losses(
        cfg, enh_center, bad_center, good_center, aux_dict, mask_norm
    )
    g_illum_map, g_corrected_lowfreq, g_res_lowfreq = _compute_lowfreq_losses(
        cfg, enh_center, bad_center, good_center, aux_dict, residual
    )
    g_fm = _compute_feature_matching_loss(cfg, D, enh_center, good_center)

    g_perceptual = zero
    if perceptual_loss_fn is not None and cfg.get("loss", {}).get("use_perceptual", True):
        g_perceptual = perceptual_loss_fn(enh_center, good_center) * cfg.get("loss", {}).get("w_perceptual", 0.1)

    g_histogram = zero
    if cfg.get("loss", {}).get("use_histogram", True):
        g_histogram = histogram_loss(enh_center, good_center) * cfg.get("loss", {}).get("w_histogram", 0.05)

    g_gain_gt_mae = zero
    if (
        cfg.get("train", {}).get("use_degradation_gt", False)
        and degradation_gt is not None
        and ("degrade_gt_gain" in degradation_gt)
        and ("gain" in aux_dict)
    ):
        gt_gain = degradation_gt["degrade_gt_gain"]
        if _use_degradation_gt_mask_weighting(cfg):
            gt_mask = degradation_gt.get("degrade_gt_mask", torch.ones_like(gt_gain))
        else:
            gt_mask = torch.ones_like(gt_gain)
        gain_pred_cmp = _prepare_gain_map(cfg, aux_dict["gain"], gt_gain.shape[-2:])
        den = gt_mask.sum().clamp_min(1.0)
        g_gain_gt_mae = (torch.abs(gain_pred_cmp - gt_gain) * gt_mask).sum() / den

    # Optional gain-shape regularizers. Kept opt-in because older configs often
    # used large coefficients that can dominate if enabled abruptly.
    g_gain_monotonic = zero
    g_gain_lap = zero
    g_row_consistency = zero
    g_gain_depth_tv = zero
    g_gain_rowstd = zero
    if "gain" in aux_dict:
        gain_map = aux_dict["gain"]
        geometry_mode = _resolve_tgc_geometry(cfg)
        lap_kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=enh_center.device,
            dtype=gain_map.dtype,
        ).view(1, 1, 3, 3)
        gain_lap = F.conv2d(gain_map, lap_kernel, padding=1)

        if geometry_mode == "curved":
            cone_mask_meta = None
            depth_map_meta = None
            apex_meta = None
            if degradation_gt is not None:
                cone_mask_meta = degradation_gt.get("degrade_gt_mask")
                depth_map_meta = degradation_gt.get("degrade_gt_depth")
                apex_meta = degradation_gt.get("degrade_gt_apex_xy")
            cone_mask, depth_map = _compute_curved_geometry(
                cfg,
                bad_center,
                good_center,
                cone_mask=cone_mask_meta,
                depth_map=depth_map_meta,
                apex_xy=apex_meta,
            )
            n_bins = int(cfg.get("train", {}).get("gain_reg_radial_bins", max(16, min(128, gain_map.shape[-2]))))
            radial_fit = torch.empty_like(gain_map)
            mono_terms = []
            depth_tv_terms = []
            for b in range(gain_map.size(0)):
                prof = _radial_profile_from_map(
                    gain_map[b, 0],
                    depth_map[b, 0],
                    cone_mask[b, 0],
                    n_bins=n_bins,
                )
                radial_fit[b, 0] = _reproject_radial_profile(prof, depth_map[b, 0])
                if prof.numel() > 1:
                    dprof = prof[1:] - prof[:-1]
                    mono_terms.append(F.relu(-dprof).mean())
                    depth_tv_terms.append(dprof.abs().mean())

            if mono_terms:
                g_gain_monotonic = torch.stack(mono_terms).mean() * gain_monotonic_w

            den = cone_mask.sum().clamp_min(1.0)
            g_gain_lap = ((gain_lap.abs() * cone_mask).sum() / den) * gain_lap_w
            tangential_res = gain_map - radial_fit
            g_row_consistency = (
                (tangential_res.abs() * cone_mask).sum() / den
            ) * cfg["train"].get("gain_row_consistency_weight", 80.0)
            if depth_tv_terms:
                g_gain_depth_tv = (
                    torch.stack(depth_tv_terms).mean()
                    * cfg["train"].get("gain_depth_tv_weight", 30.0)
                )
            tangential_std = torch.sqrt((tangential_res.pow(2) * cone_mask).sum() / den + 1e-8)
            g_gain_rowstd = tangential_std * cfg["train"].get("gain_row_std_weight", 25.0)
        else:
            depth_diff = gain_map[:, :, 1:, :] - gain_map[:, :, :-1, :]
            g_gain_monotonic = F.relu(-depth_diff).mean() * gain_monotonic_w
            g_gain_lap = gain_lap.abs().mean() * gain_lap_w

            row_mean = gain_map.mean(dim=-1, keepdim=True)
            g_row_consistency = ((gain_map - row_mean).abs().mean()) * cfg["train"].get("gain_row_consistency_weight", 80.0)
            g_gain_depth_tv = (
                torch.abs(row_mean[:, :, 1:, :] - row_mean[:, :, :-1, :]).mean()
                * cfg["train"].get("gain_depth_tv_weight", 30.0)
            )
            row_std = gain_map.std(dim=-1).mean()
            g_gain_rowstd = row_std * cfg["train"].get("gain_row_std_weight", 25.0)

    use_legacy_gain_regs = bool(cfg["train"].get("use_legacy_gain_regs", False))
    if use_legacy_gain_regs:
        g_gain_legacy = (
            g_gain_monotonic + g_gain_lap + g_row_consistency + g_gain_depth_tv + g_gain_rowstd
        )
    else:
        g_gain_legacy = zero

    _debug_gain_outputs(cfg, aux_dict, epoch, batch_idx)

    g_id = torch.nn.functional.l1_loss(enh_center, bad_center) * (id_w * identity.mean())
    g_t = temporal_smooth(enh_seq) * t_w
    t_prof_w = float(cfg.get("train", {}).get("temporal_profile_weight", 0.0))
    t_prof_k = int(cfg.get("train", {}).get("temporal_profile_kernel", 9))
    if t_prof_w > 0.0:
        g_t_profile = _temporal_profile_consistency_loss(enh_seq, kernel=t_prof_k) * t_prof_w
    else:
        g_t_profile = zero
    scan_pred = enh_center.mean(dim=-1).mean(dim=1)
    scan_good = good_center.mean(dim=-1).mean(dim=1)
    g_scanline = torch.abs(scan_pred - scan_good).mean() * cfg["train"].get("scanline_weight", 50.0)

    total = (
        _as_tensor(g_adv, enh_center)
        + _as_tensor(g_l1, enh_center)
        + _as_tensor(g_ssim, enh_center)
        + _as_tensor(g_edge_pred, enh_center)
        + _as_tensor(g_edge, enh_center)
        + _as_tensor(g_illum, enh_center)
        + _as_tensor(g_lr, enh_center)
        + _as_tensor(g_id, enh_center)
        + _as_tensor(g_t, enh_center)
        + _as_tensor(g_t_profile, enh_center)
        + _as_tensor(g_fm, enh_center)
        + _as_tensor(res_sup, enh_center)
        + _as_tensor(res_mag, enh_center)
        + _as_tensor(res_tv, enh_center)
        + _as_tensor(g_illum_map, enh_center)
        + _as_tensor(g_corrected_lowfreq, enh_center)
        + _as_tensor(g_res_lowfreq, enh_center)
        + _as_tensor(g_gain, enh_center)
        + _as_tensor(g_gain_tv, enh_center)
        + _as_tensor(g_gain_legacy, enh_center)
        + _as_tensor(g_perceptual, enh_center)
        + _as_tensor(g_histogram, enh_center)
        + _as_tensor(g_scanline, enh_center)
    )

    terms = {
        "g_adv": g_adv,
        "g_l1": g_l1,
        "g_ssim": g_ssim,
        "g_edge_pred": g_edge_pred,
        "g_edge": g_edge,
        "g_illum": g_illum,
        "g_lr": g_lr,
        "g_id": g_id,
        "g_t": g_t,
        "g_t_profile": g_t_profile,
        "g_fm": g_fm,
        "res_sup": res_sup,
        "res_mag": res_mag,
        "res_tv": res_tv,
        "g_illum_map": g_illum_map,
        "g_corrected_lowfreq": g_corrected_lowfreq,
        "g_res_lowfreq": g_res_lowfreq,
        "g_gain": g_gain,
        "g_gain_tv": g_gain_tv,
        "g_gain_legacy": g_gain_legacy,
        "g_gain_monotonic": g_gain_monotonic,
        "g_gain_lap": g_gain_lap,
        "g_row_consistency": g_row_consistency,
        "g_gain_depth_tv": g_gain_depth_tv,
        "g_gain_rowstd": g_gain_rowstd,
        "g_gain_gt_mae": g_gain_gt_mae,
        "g_perceptual": g_perceptual,
        "g_histogram": g_histogram,
        "g_patch": g_l1,
    }
    return total, terms


def _update_ema_model(model, ema_model, decay):
    """EMA-update parameters and sync buffers (e.g., BatchNorm running stats)."""
    with torch.no_grad():
        d = float(decay)
        one_minus = 1.0 - d
        for p, p_ema in zip(model.parameters(), ema_model.parameters()):
            p_ema.data.mul_(d).add_(p.data, alpha=one_minus)
        for b, b_ema in zip(model.buffers(), ema_model.buffers()):
            b_ema.data.copy_(b.data)


def train_epoch(cfg, loader, G, D, g_opt, d_opt, device, epoch, ema_G=None, ema_decay=0.999, label_flip_prob=0.03, perceptual_loss_fn=None):
    """
    Refactored epoch loop that delegates major logic to focused helpers.
    Keeps the same return format as the legacy implementation.
    """
    G.train()
    D.train()

    log_interval = cfg["train"]["log_interval"]
    grad_clip = cfg.get("optim", {}).get("grad_clip", cfg["train"].get("grad_clip", 1.0))
    gain_monotonic_w = cfg["train"].get("gain_monotonic_weight", cfg["train"].get("gain_weight", 1.0))
    gain_lap_w = cfg["train"].get("gain_lap_weight", 1.0)
    gc_input_weight = cfg["train"].get("gc_input_weight", cfg["train"].get("gc_weight", 0.1))

    w_adv = _resolve_adv_weight(cfg, epoch)
    model_type = cfg["model"].get("type", "default")

    running_G = 0.0
    running_D = 0.0
    running_terms = defaultdict(float)
    last_total = torch.tensor(0.0, device=device)
    last_d_loss = torch.tensor(0.0, device=device)
    last_terms = {}
    steps = 0
    total_steps = len(loader) if hasattr(loader, "__len__") else None

    for i, batch in enumerate(tqdm(loader, desc=f"Ep {epoch}")):
        steps += 1
        frames = batch["frames"].to(device)
        bad_center = batch["bad_center"].to(device)
        good_center = batch["good_center"].to(device)
        identity = batch["identity"].to(device)
        degradation_gt = _extract_degradation_gt_from_batch(batch, device, cfg=cfg)

        frames_in, t = _build_generator_input(frames, bad_center, cfg)
        geo = _prepare_model_geometry_inputs(cfg, batch, bad_center, good_center, frames_in.shape[-2:])
        enh_center_raw, aux_dict = _extract_pred_and_aux(
            _forward_generator_with_geometry(G, frames_in, geometry=geo)
        )
        enh_center, _ = _resolve_effective_output(cfg, enh_center_raw, aux_dict, bad_center)
        enh_seq = _build_temporal_output_sequence(cfg, frames_in, enh_center, aux_dict)

        d_loss = _run_discriminator_step(
            cfg,
            D,
            d_opt,
            good_center,
            enh_center,
            epoch,
            i,
            w_adv,
            label_flip_prob,
        )

        G.zero_grad(set_to_none=True)
        if model_type == "physics_gain":
            total, terms = _compute_physics_generator_losses(
                cfg,
                D,
                enh_center,
                bad_center,
                good_center,
                aux_dict,
                w_adv,
                perceptual_loss_fn,
                gain_monotonic_w,
                gain_lap_w,
                gc_input_weight,
            )
        else:
            total, terms = _compute_nonphysics_generator_losses(
                cfg,
                D,
                enh_center,
                bad_center,
                good_center,
                identity,
                aux_dict,
                enh_seq,
                w_adv,
                perceptual_loss_fn,
                gain_monotonic_w,
                gain_lap_w,
                epoch,
                i,
                degradation_gt=degradation_gt,
            )

        total.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), grad_clip)
        g_opt.step()

        if ema_G is not None:
            _update_ema_model(G, ema_G, ema_decay)

        running_G += total.item()
        running_D += d_loss.item()
        terms_scalar = _loss_terms_to_scalars(terms)
        for name, value in terms_scalar.items():
            if isinstance(value, (int, float)):
                fv = float(value)
                if math.isfinite(fv):
                    running_terms[name] += fv

        if (i + 1) % log_interval == 0:
            n = i + 1
            avg_g = running_G / n
            avg_d = running_D / n
            lr_g = _get_optimizer_lr(g_opt)
            lr_d = _get_optimizer_lr(d_opt)
            avg_terms = {k: v / n for k, v in running_terms.items()}
            top_terms, dominant_term = _top_loss_terms(avg_terms, top_k=6)
            if total_steps is not None:
                print(
                    f"[Ep {epoch} {n}/{total_steps}] "
                    f"G={avg_g:.4f} D={avg_d:.4f} "
                    f"lr_g={lr_g:.2e} lr_d={lr_d:.2e} w_adv={w_adv:.3g}"
                )
            else:
                print(
                    f"[Ep {epoch} {n}] "
                    f"G={avg_g:.4f} D={avg_d:.4f} "
                    f"lr_g={lr_g:.2e} lr_d={lr_d:.2e} w_adv={w_adv:.3g}"
                )
            if top_terms:
                print("  terms: " + " | ".join(top_terms))
            for hint in _loss_balance_hints(avg_terms, avg_d, w_adv, dominant_term):
                print("  hint:", hint)

        last_total = total
        last_d_loss = d_loss
        last_terms = terms

    if steps > 0:
        losses_dict = {"total": running_G / steps, "d_loss": running_D / steps}
        losses_dict.update({k: v / steps for k, v in running_terms.items()})
    else:
        losses_dict = {"total": last_total.item(), "d_loss": last_d_loss.item()}
        losses_dict.update(_loss_terms_to_scalars(last_terms))
    return losses_dict, losses_dict["d_loss"]

@torch.no_grad()
def validate(
    cfg,
    loader,
    G,
    device,
    perceptual_loss_fn=None,
    epoch=None,
    eval_cfg_key="val",
    eval_name="val",
    metrics_out_dir=None,
    clip_epoch_tag=None,
):
    """
    Report reconstruction and robustness metrics vs clean center.
    Includes a TGC-specific depth-profile improvement score.
    """
    from utils.ssim import ssim

    G.eval()
    metrics = {
        "L1": [],
        "SSIM": [],
        "PSNR": [],
        "GradCorr": [],
        "PatchL1": [],
        "Histogram": [],
        "MaskedL1": [],
        "MaskedSSIM": [],
        "NMI": [],
        "AnatomyNMI": [],
        "AnatomyGradCorr": [],
        "AnatomyNMI_Input": [],
        "AnatomyNMI_Target": [],
        "AnatomyGradCorr_Input": [],
        "AnatomyGradCorr_Target": [],
        "AnatomyMaskCoverage": [],
        "HistWD": [],
        "HistWDImprove": [],
        "HistWDDepth": [],
        "HistWDDepthImprove": [],
        "TemporalSeqMAD": [],
        "TemporalSeqProfileL1": [],
        "TGCProfileErr": [],
        "TGCImprove": [],
        "TGCProfileCorr": [],
        "TGCMonoViolation": [],
        "TGCMonoViolationRate": [],
    }

    if perceptual_loss_fn is not None:
        metrics["Perceptual"] = []

    train_cfg = cfg.get("train", {}) or {}
    gt_eval_enabled = bool(train_cfg.get("use_degradation_gt", False)) and bool(
        train_cfg.get("degradation_gt_eval", True)
    )
    if gt_eval_enabled:
        metrics["GainGT_MAE"] = []
        metrics["GainGT_RMSE"] = []
        metrics["GainGT_LogMAE"] = []
        metrics["GainGT_LogRMSE"] = []
        metrics["GainGT_ProfileErr"] = []
        metrics["GainGT_ProfileCorr"] = []
        metrics["GainGT_ProfileSlopeErr"] = []
        metrics["GainGT_ProfileCurvErr"] = []
        metrics["GainDelta_MAE"] = []

    resolved_eval_name = str(eval_name).strip() if eval_name is not None else str(eval_cfg_key).strip()
    if not resolved_eval_name:
        resolved_eval_name = "val"
    resolved_eval_name_l = resolved_eval_name.lower()
    raw_eval_cfg = cfg.get(eval_cfg_key, {}) or {}
    eval_cfg = _resolve_eval_cfg(cfg, eval_cfg_key)
    eval_hist_bins = _resolve_eval_hist_bins(cfg, eval_cfg)
    eval_depth_bins = _resolve_eval_depth_bins(cfg, eval_cfg)
    eval_gain_profile_bins = _resolve_eval_gain_profile_bins(cfg, eval_cfg)
    anatomy_weight_edges = bool(eval_cfg.get("anatomy_weight_edges", True))
    anatomy_nmi_mode = str(eval_cfg.get("anatomy_nmi_mode", "gradient")).strip().lower()
    if anatomy_nmi_mode not in ("intensity", "gradient"):
        anatomy_nmi_mode = "gradient"
    anatomy_nmi_bins = max(8, int(eval_cfg.get("anatomy_nmi_bins", eval_hist_bins)))
    anatomy_eps = max(1e-12, float(eval_cfg.get("anatomy_eps", 1e-6)))
    measure_inference_time = bool(eval_cfg.get("measure_inference_time", resolved_eval_name_l == "test"))
    inference_sample_rows = []
    inference_sample_index = 0
    model_label = str(cfg.get("model", {}).get("type", "model")).strip().lower() or "model"
    device_label = str(device)
    run_dir_label = str(cfg.get("save", {}).get("out_dir", ""))
    if measure_inference_time:
        metrics["InferenceTimeMs"] = []
        metrics["InferenceFPS"] = []
    export_bad_reference_metrics = bool(
        eval_cfg.get("export_bad_reference_metrics", resolved_eval_name_l == "test")
    )
    export_delta_metrics = bool(eval_cfg.get("export_delta_metrics", export_bad_reference_metrics))

    if export_bad_reference_metrics:
        for key in (
            "Bad_L1",
            "Bad_SSIM",
            "Bad_PSNR",
            "Bad_GradCorr",
            "Bad_PatchL1",
            "Bad_Histogram",
            "Bad_MaskedL1",
            "Bad_MaskedSSIM",
            "Bad_NMI",
            "Bad_AnatomyGradCorr_Target",
            "Bad_AnatomyNMI_Target",
            "Bad_HistWD",
            "Bad_HistWDDepth",
            "Bad_TGCProfileErr",
            "Bad_TGCProfileCorr",
        ):
            metrics[key] = []
        if perceptual_loss_fn is not None:
            metrics["Bad_Perceptual"] = []

    if export_delta_metrics:
        for key in (
            "Delta_L1",
            "Delta_SSIM",
            "Delta_PSNR",
            "Delta_GradCorr",
            "Delta_PatchL1",
            "Delta_Histogram",
            "Delta_MaskedL1",
            "Delta_MaskedSSIM",
            "Delta_NMI",
            "Delta_AnatomyGradCorr_Target",
            "Delta_AnatomyNMI_Target",
            "Delta_HistWD",
            "Delta_HistWDDepth",
            "Delta_TGCProfileErr",
            "Delta_TGCProfileCorr",
        ):
            metrics[key] = []
        if perceptual_loss_fn is not None:
            metrics["Delta_Perceptual"] = []

    tgc_eval_cfg = eval_cfg.get("tgc_eval", {}) or {}
    compute_nr_tgc = bool(eval_cfg.get("compute_tgc_metrics", False))
    if eval_cfg_key == "test" and not (
        isinstance(raw_eval_cfg, dict) and ("compute_tgc_metrics" in raw_eval_cfg)
    ):
        compute_nr_tgc = True
    nr_max_batches = int(eval_cfg.get("tgc_metrics_max_batches", 0))
    nr_stride = max(1, int(eval_cfg.get("tgc_metrics_stride", 1)))
    nr_compute_niqe = bool(eval_cfg.get("tgc_metrics_compute_niqe", tgc_eval_cfg.get("compute_niqe", False)))
    nr_compute_brisque = bool(
        eval_cfg.get("tgc_metrics_compute_brisque", tgc_eval_cfg.get("compute_brisque", False))
    )

    compute_clip_tgc = bool(tgc_eval_cfg.get("enabled", eval_cfg.get("compute_tgc_eval_clip", False)))
    if compute_clip_tgc and (FrameOptions is None or evaluate_clip is None or save_clip_outputs is None):
        print(f"[WARN] {resolved_eval_name}.tgc_eval is enabled but clip-level tgc_metrics imports are unavailable.")
        compute_clip_tgc = False
    clip_stride = max(1, int(tgc_eval_cfg.get("stride", 1)))
    clip_max_frames = max(0, int(tgc_eval_cfg.get("max_frames", 0)))
    clip_generated_frames = []
    clip_reference_frames = []
    clip_bad_frames = []
    clip_seen = 0

    nr_key_map = [
        ("NR_U_cov", "U_cov"),
        ("NR_U_skew", "U_skew"),
        ("NR_log_slope", "log_slope"),
        ("NR_U_low", "U_low"),
        ("NR_enl_mean", "enl_mean"),
        ("NR_glcm_contrast_mean", "glcm_contrast_mean"),
        ("NR_glcm_homogeneity_mean", "glcm_homogeneity_mean"),
        ("NR_glcm_energy_mean", "glcm_energy_mean"),
        ("NR_glcm_entropy_mean", "glcm_entropy_mean"),
        ("NR_tenengrad_mean", "tenengrad_mean"),
        ("NR_gradient_energy_mean", "gradient_energy_mean"),
        ("NR_global_contrast_std", "global_contrast_std"),
        ("NR_speckle_contrast_mean", "speckle_contrast_mean"),
        ("NR_dark_fraction", "dark_fraction"),
    ]
    if nr_compute_niqe:
        nr_key_map.append(("NR_niqe", "niqe"))
    if nr_compute_brisque:
        nr_key_map.append(("NR_brisque", "brisque"))
    nr_keys = [out_key for out_key, _ in nr_key_map]
    if compute_nr_tgc:
        if evaluate_tgc_frame_with_options is None:
            print(f"[WARN] {resolved_eval_name}.compute_tgc_metrics is enabled but tgc_metrics import failed.")
            compute_nr_tgc = False
        else:
            for key in nr_keys:
                metrics[key] = []

    nr_eval_batches = 0
    nr_warned = False

    for batch_idx, batch in enumerate(tqdm(loader, desc=resolved_eval_name)):
        frames = batch["frames"].to(device)
        bad_center = batch["bad_center"].to(device)
        good_center = batch["good_center"].to(device)
        frames_in, _ = _build_generator_input(frames, bad_center, cfg)

        geo = _prepare_model_geometry_inputs(cfg, batch, bad_center, good_center, frames_in.shape[-2:])
        infer_t0 = None
        if measure_inference_time:
            if device.type == "cuda":
                torch.cuda.synchronize(device=device)
            infer_t0 = time.perf_counter()
        pred_raw, aux = _extract_pred_and_aux(
            _forward_generator_with_geometry(G, frames_in, geometry=geo)
        )
        if measure_inference_time and infer_t0 is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device=device)
            batch_inference_ms = (time.perf_counter() - infer_t0) * 1000.0
            batch_size_for_timing = max(1, int(frames_in.shape[0]))
            per_sample_ms = float(batch_inference_ms / float(batch_size_for_timing))
            per_sample_fps = float(1000.0 / max(per_sample_ms, 1e-9))
            for _ in range(batch_size_for_timing):
                metrics["InferenceTimeMs"].append(per_sample_ms)
                metrics["InferenceFPS"].append(per_sample_fps)
                inference_sample_rows.append(
                    {
                        "sample_index": int(inference_sample_index),
                        "batch_index": int(batch_idx),
                        "batch_size": int(batch_size_for_timing),
                        "inference_time_ms": per_sample_ms,
                        "eval_name": resolved_eval_name,
                        "model_type": model_label,
                        "device": device_label,
                        "run_dir": run_dir_label,
                    }
                )
                inference_sample_index += 1

        # ensure shapes align [B,1,H,W]
        if bad_center.dim() == 3:
            bad_center = bad_center.unsqueeze(1)
        if good_center.dim() == 3:
            good_center = good_center.unsqueeze(1)
        pred, _ = _resolve_effective_output(cfg, pred_raw, aux, bad_center)
        if bad_center.shape[-2:] != pred.shape[-2:]:
            bad_eval = F.interpolate(bad_center, size=pred.shape[-2:], mode="bilinear", align_corners=False)
        else:
            bad_eval = bad_center
        if good_center.shape[-2:] != pred.shape[-2:]:
            good_eval = F.interpolate(good_center, size=pred.shape[-2:], mode="bilinear", align_corners=False)
        else:
            good_eval = good_center
        eval_mask, eval_depth_map = _resolve_eval_mask_and_depth(
            cfg,
            batch,
            bad_eval,
            good_eval,
            pred.shape[-2:],
        )

        if gt_eval_enabled and ("gain" in aux) and ("degrade_gt_gain" in batch):
            gt_gain = _gt_gain_to_correction_target(cfg, _ensure_4d(batch["degrade_gt_gain"].to(device)))
            gt_delta = _ensure_4d(batch["degrade_gt_delta"].to(device)) if "degrade_gt_delta" in batch else None
            gt_mask = (
                _ensure_4d(batch["degrade_gt_mask"].to(device)).clamp(0.0, 1.0)
                if "degrade_gt_mask" in batch
                else torch.ones_like(gt_gain)
            )

            gain_pred = _prepare_gain_map(cfg, aux["gain"], gt_gain.shape[-2:])
            if bad_center.shape[-2:] != gt_gain.shape[-2:]:
                bad_ref = F.interpolate(bad_center, size=gt_gain.shape[-2:], mode="bilinear", align_corners=False)
            else:
                bad_ref = bad_center

            den = gt_mask.sum().clamp_min(1.0)
            gain_diff = gain_pred - gt_gain
            gain_mae = (gain_diff.abs() * gt_mask).sum() / den
            gain_rmse = torch.sqrt((gain_diff.pow(2) * gt_mask).sum() / den + 1e-8)
            metrics["GainGT_MAE"].append(float(gain_mae.item()))
            metrics["GainGT_RMSE"].append(float(gain_rmse.item()))

            log_gain_diff = torch.log(gain_pred.clamp_min(1e-6)) - torch.log(gt_gain.clamp_min(1e-6))
            log_gain_mae = (log_gain_diff.abs() * gt_mask).sum() / den
            log_gain_rmse = torch.sqrt((log_gain_diff.pow(2) * gt_mask).sum() / den + 1e-8)
            metrics["GainGT_LogMAE"].append(float(log_gain_mae.item()))
            metrics["GainGT_LogRMSE"].append(float(log_gain_rmse.item()))

            gain_depth = eval_depth_map
            if gain_depth.shape[-2:] != gt_gain.shape[-2:]:
                gain_depth = F.interpolate(
                    gain_depth, size=gt_gain.shape[-2:], mode="bilinear", align_corners=False
                )
            shape_metrics = _gain_profile_shape_metrics(
                cfg,
                gain_pred,
                gt_gain,
                gt_mask,
                depth_map=gain_depth,
                n_bins=eval_gain_profile_bins,
            )
            if math.isfinite(shape_metrics["profile_err"]):
                metrics["GainGT_ProfileErr"].append(float(shape_metrics["profile_err"]))
            if math.isfinite(shape_metrics["profile_corr"]):
                metrics["GainGT_ProfileCorr"].append(float(shape_metrics["profile_corr"]))
            if math.isfinite(shape_metrics["profile_slope_err"]):
                metrics["GainGT_ProfileSlopeErr"].append(float(shape_metrics["profile_slope_err"]))
            if math.isfinite(shape_metrics["profile_curv_err"]):
                metrics["GainGT_ProfileCurvErr"].append(float(shape_metrics["profile_curv_err"]))

            if gt_delta is not None:
                if gt_delta.shape[-2:] != gt_gain.shape[-2:]:
                    gt_delta = F.interpolate(gt_delta, size=gt_gain.shape[-2:], mode="bilinear", align_corners=False)
                delta_pred = _correction_delta_from_gain(cfg, bad_ref, gain_pred)
                delta_mae = (torch.abs(delta_pred - gt_delta) * gt_mask).sum() / den
                metrics["GainDelta_MAE"].append(float(delta_mae.item()))

        if compute_clip_tgc:
            pred_np = pred.detach().cpu().numpy()
            good_np = good_eval.detach().cpu().numpy()
            bad_np = bad_eval.detach().cpu().numpy()
            for bi in range(pred_np.shape[0]):
                if clip_max_frames > 0 and len(clip_generated_frames) >= clip_max_frames:
                    break
                if clip_seen % clip_stride != 0:
                    clip_seen += 1
                    continue

                pred_frame = _to_gray_2d_frame(pred_np[bi])
                good_frame = _to_gray_2d_frame(good_np[bi])
                bad_frame = _to_gray_2d_frame(bad_np[bi])
                clip_generated_frames.append(pred_frame)
                clip_reference_frames.append(good_frame)
                clip_bad_frames.append(bad_frame)
                clip_seen += 1

        # Traditional metrics (less reliable with misalignment)
        pred_l1 = F.l1_loss(pred, good_eval).item()
        pred_ssim = ssim(pred, good_eval).item()
        pred_psnr = psnr(pred, good_eval)
        metrics["L1"].append(pred_l1)
        metrics["SSIM"].append(pred_ssim)
        metrics["PSNR"].append(pred_psnr)

        # Robust metrics (better for misaligned data)
        pred_gradcorr = (1.0 - gradient_correlation_loss(pred, good_eval)).item()
        metrics["GradCorr"].append(pred_gradcorr)

        # Patch-based L1 (more robust)
        patch_size = min(32, pred.shape[-1] // 4, pred.shape[-2] // 4)
        patch_eval_patches = int(eval_cfg.get("patch_eval_patches", 5))
        if patch_size >= 8:
            pred_patch_l1 = patch_reconstruction_loss(
                pred,
                good_eval,
                patch_size=patch_size,
                deterministic=True,
                num_patches=patch_eval_patches,
            )
            pred_patch_l1 = pred_patch_l1.item()
        else:
            pred_patch_l1 = pred_l1
        metrics["PatchL1"].append(pred_patch_l1)

        # Histogram similarity
        pred_histogram = 1.0 - histogram_loss(pred, good_eval).item()
        metrics["Histogram"].append(pred_histogram)

        # Masked paired metrics (degradation mask -> curved cone mask -> full frame).
        mask_den = eval_mask.sum().clamp_min(1.0)
        pred_masked_l1 = (torch.abs(pred - good_eval) * eval_mask).sum() / mask_den
        pred_masked_l1 = float(pred_masked_l1.item())
        pred_masked_ssim = float(ssim(pred * eval_mask, good_eval * eval_mask).item())
        metrics["MaskedL1"].append(pred_masked_l1)
        metrics["MaskedSSIM"].append(pred_masked_ssim)
        anatomy_mask = _resolve_anatomy_focus_mask(
            cfg,
            eval_cfg,
            bad_eval,
            good_eval,
            eval_mask,
            anatomy_eps,
        )
        metrics["AnatomyMaskCoverage"].append(float(anatomy_mask.mean().item()))

        pred_anatomy_gradcorr_input = float(
            anatomy_gradcorr(
                pred,
                bad_eval,
                mask=anatomy_mask,
                weight_edges=anatomy_weight_edges,
                eps=anatomy_eps,
            ).item()
        )
        pred_anatomy_gradcorr_target = float(
            anatomy_gradcorr(
                pred,
                good_eval,
                mask=anatomy_mask,
                weight_edges=anatomy_weight_edges,
                eps=anatomy_eps,
            ).item()
        )
        metrics["AnatomyGradCorr"].append(pred_anatomy_gradcorr_input)
        metrics["AnatomyGradCorr_Input"].append(pred_anatomy_gradcorr_input)
        metrics["AnatomyGradCorr_Target"].append(pred_anatomy_gradcorr_target)

        pred_anatomy_nmi_input = anatomy_nmi(
            pred,
            bad_eval,
            mask=anatomy_mask,
            bins=anatomy_nmi_bins,
            mode=anatomy_nmi_mode,
            eps=anatomy_eps,
        )
        pred_anatomy_nmi_target = anatomy_nmi(
            pred,
            good_eval,
            mask=anatomy_mask,
            bins=anatomy_nmi_bins,
            mode=anatomy_nmi_mode,
            eps=anatomy_eps,
        )
        if torch.isfinite(pred_anatomy_nmi_input):
            pred_anatomy_nmi_input_f = float(pred_anatomy_nmi_input.item())
            metrics["AnatomyNMI"].append(pred_anatomy_nmi_input_f)
            metrics["AnatomyNMI_Input"].append(pred_anatomy_nmi_input_f)
        if torch.isfinite(pred_anatomy_nmi_target):
            metrics["AnatomyNMI_Target"].append(float(pred_anatomy_nmi_target.item()))

        if export_bad_reference_metrics:
            bad_l1 = F.l1_loss(bad_eval, good_eval).item()
            bad_ssim = ssim(bad_eval, good_eval).item()
            bad_psnr = psnr(bad_eval, good_eval)
            bad_gradcorr = (1.0 - gradient_correlation_loss(bad_eval, good_eval)).item()
            if patch_size >= 8:
                bad_patch_l1 = patch_reconstruction_loss(
                    bad_eval,
                    good_eval,
                    patch_size=patch_size,
                    deterministic=True,
                    num_patches=patch_eval_patches,
                ).item()
            else:
                bad_patch_l1 = bad_l1
            bad_histogram = 1.0 - histogram_loss(bad_eval, good_eval).item()
            bad_masked_l1 = float((((bad_eval - good_eval).abs() * eval_mask).sum() / mask_den).item())
            bad_masked_ssim = float(ssim(bad_eval * eval_mask, good_eval * eval_mask).item())

            metrics["Bad_L1"].append(bad_l1)
            metrics["Bad_SSIM"].append(bad_ssim)
            metrics["Bad_PSNR"].append(bad_psnr)
            metrics["Bad_GradCorr"].append(bad_gradcorr)
            metrics["Bad_PatchL1"].append(bad_patch_l1)
            metrics["Bad_Histogram"].append(bad_histogram)
            metrics["Bad_MaskedL1"].append(bad_masked_l1)
            metrics["Bad_MaskedSSIM"].append(bad_masked_ssim)

            bad_anatomy_gradcorr_target = float(
                anatomy_gradcorr(
                    bad_eval,
                    good_eval,
                    mask=anatomy_mask,
                    weight_edges=anatomy_weight_edges,
                    eps=anatomy_eps,
                ).item()
            )
            bad_anatomy_nmi_target = anatomy_nmi(
                bad_eval,
                good_eval,
                mask=anatomy_mask,
                bins=anatomy_nmi_bins,
                mode=anatomy_nmi_mode,
                eps=anatomy_eps,
            )
            metrics["Bad_AnatomyGradCorr_Target"].append(bad_anatomy_gradcorr_target)
            if torch.isfinite(bad_anatomy_nmi_target):
                bad_anatomy_nmi_target_f = float(bad_anatomy_nmi_target.item())
                metrics["Bad_AnatomyNMI_Target"].append(bad_anatomy_nmi_target_f)
            else:
                bad_anatomy_nmi_target_f = None

            if export_delta_metrics:
                metrics["Delta_L1"].append(bad_l1 - pred_l1)
                metrics["Delta_SSIM"].append(pred_ssim - bad_ssim)
                metrics["Delta_PSNR"].append(pred_psnr - bad_psnr)
                metrics["Delta_GradCorr"].append(pred_gradcorr - bad_gradcorr)
                metrics["Delta_PatchL1"].append(bad_patch_l1 - pred_patch_l1)
                metrics["Delta_Histogram"].append(pred_histogram - bad_histogram)
                metrics["Delta_MaskedL1"].append(bad_masked_l1 - pred_masked_l1)
                metrics["Delta_MaskedSSIM"].append(pred_masked_ssim - bad_masked_ssim)
                metrics["Delta_AnatomyGradCorr_Target"].append(
                    pred_anatomy_gradcorr_target - bad_anatomy_gradcorr_target
                )
                if torch.isfinite(pred_anatomy_nmi_target) and bad_anatomy_nmi_target_f is not None:
                    metrics["Delta_AnatomyNMI_Target"].append(
                        float(pred_anatomy_nmi_target.item()) - bad_anatomy_nmi_target_f
                    )

        sample_nmi = []
        sample_bad_nmi = []
        sample_wd = []
        sample_wd_bad = []
        sample_wd_depth = []
        sample_wd_depth_bad = []
        for bi in range(pred.shape[0]):
            m2 = eval_mask[bi, 0]
            if float(m2.sum().item()) < 16.0:
                continue
            p_vals = _masked_values_np(pred[bi, 0], m2)
            g_vals = _masked_values_np(good_eval[bi, 0], m2)
            b_vals = _masked_values_np(bad_eval[bi, 0], m2)

            nmi_pg = _normalized_mutual_information_from_values(p_vals, g_vals, bins=eval_hist_bins)
            nmi_bg = _normalized_mutual_information_from_values(b_vals, g_vals, bins=eval_hist_bins)
            wd_pg = _hist_wasserstein_from_values(p_vals, g_vals, bins=eval_hist_bins)
            wd_bg = _hist_wasserstein_from_values(b_vals, g_vals, bins=eval_hist_bins)
            wd_pg_depth = _depth_binned_hist_wd_from_maps(
                pred[bi, 0],
                good_eval[bi, 0],
                eval_depth_map[bi, 0],
                m2,
                hist_bins=eval_hist_bins,
                depth_bins=eval_depth_bins,
            )
            wd_bg_depth = _depth_binned_hist_wd_from_maps(
                bad_eval[bi, 0],
                good_eval[bi, 0],
                eval_depth_map[bi, 0],
                m2,
                hist_bins=eval_hist_bins,
                depth_bins=eval_depth_bins,
            )

            if math.isfinite(nmi_pg):
                sample_nmi.append(float(nmi_pg))
            if math.isfinite(nmi_bg):
                sample_bad_nmi.append(float(nmi_bg))
            if math.isfinite(wd_pg):
                sample_wd.append(float(wd_pg))
            if math.isfinite(wd_bg):
                sample_wd_bad.append(float(wd_bg))
            if math.isfinite(wd_pg_depth):
                sample_wd_depth.append(float(wd_pg_depth))
            if math.isfinite(wd_bg_depth):
                sample_wd_depth_bad.append(float(wd_bg_depth))

        if sample_nmi:
            pred_nmi = float(np.mean(sample_nmi))
            metrics["NMI"].append(pred_nmi)
        if sample_wd:
            pred_hist_wd = float(np.mean(sample_wd))
            metrics["HistWD"].append(pred_hist_wd)
        if sample_wd_bad and sample_wd:
            bad_hist_wd = float(np.mean(sample_wd_bad))
            metrics["HistWDImprove"].append(float(bad_hist_wd - np.mean(sample_wd)))
        if sample_wd_depth:
            pred_hist_wd_depth = float(np.mean(sample_wd_depth))
            metrics["HistWDDepth"].append(pred_hist_wd_depth)
        if sample_wd_depth_bad and sample_wd_depth:
            bad_hist_wd_depth = float(np.mean(sample_wd_depth_bad))
            metrics["HistWDDepthImprove"].append(float(bad_hist_wd_depth - np.mean(sample_wd_depth)))

        if export_bad_reference_metrics:
            if sample_bad_nmi:
                bad_nmi = float(np.mean(sample_bad_nmi))
                metrics["Bad_NMI"].append(bad_nmi)
                if export_delta_metrics and sample_nmi:
                    metrics["Delta_NMI"].append(pred_nmi - bad_nmi)
            if sample_wd_bad:
                metrics["Bad_HistWD"].append(float(np.mean(sample_wd_bad)))
                if export_delta_metrics and sample_wd:
                    metrics["Delta_HistWD"].append(float(np.mean(sample_wd_bad) - np.mean(sample_wd)))
            if sample_wd_depth_bad:
                metrics["Bad_HistWDDepth"].append(float(np.mean(sample_wd_depth_bad)))
                if export_delta_metrics and sample_wd_depth:
                    metrics["Delta_HistWDDepth"].append(
                        float(np.mean(sample_wd_depth_bad) - np.mean(sample_wd_depth))
                    )

        temporal_seq = _build_temporal_output_sequence(cfg, frames_in, pred, aux)
        seq_mad, seq_prof = _temporal_sequence_metrics(
            temporal_seq,
            kernel=int(cfg.get("train", {}).get("temporal_profile_kernel", 9)),
        )
        if math.isfinite(seq_mad):
            metrics["TemporalSeqMAD"].append(float(seq_mad))
        if math.isfinite(seq_prof):
            metrics["TemporalSeqProfileL1"].append(float(seq_prof))

        # TGC-specific paired metrics
        tgc_improve, tgc_pred_err = tgc_profile_improvement(pred, bad_eval, good_eval)
        tgc_corr = tgc_profile_correlation(pred, good_eval)
        tgc_mono_violation, tgc_mono_rate = tgc_monotonicity_violation(pred, bad_eval)
        metrics["TGCImprove"].append(tgc_improve)
        metrics["TGCProfileErr"].append(tgc_pred_err)
        metrics["TGCProfileCorr"].append(tgc_corr)
        metrics["TGCMonoViolation"].append(tgc_mono_violation)
        metrics["TGCMonoViolationRate"].append(tgc_mono_rate)

        if export_bad_reference_metrics:
            _, tgc_bad_err = tgc_profile_improvement(bad_eval, bad_eval, good_eval)
            tgc_bad_corr = tgc_profile_correlation(bad_eval, good_eval)
            metrics["Bad_TGCProfileErr"].append(tgc_bad_err)
            metrics["Bad_TGCProfileCorr"].append(tgc_bad_corr)
            if export_delta_metrics:
                metrics["Delta_TGCProfileErr"].append(tgc_bad_err - tgc_pred_err)
                metrics["Delta_TGCProfileCorr"].append(tgc_corr - tgc_bad_corr)

        # Optional no-reference TGC/texture metrics on predicted frames only.
        use_nr_metrics = compute_nr_tgc and (batch_idx % nr_stride == 0)
        if use_nr_metrics and nr_max_batches > 0 and nr_eval_batches >= nr_max_batches:
            use_nr_metrics = False

        if use_nr_metrics:
            nr_eval_batches += 1
            pred_np = pred.detach().cpu().numpy()
            for bi in range(pred_np.shape[0]):
                frame_np = pred_np[bi]
                if frame_np.ndim == 3:
                    frame_np = frame_np[0]
                try:
                    nr = evaluate_tgc_frame_with_options(
                        frame_np,
                        ref_frame=None,
                        compute_niqe=nr_compute_niqe,
                        compute_brisque=nr_compute_brisque,
                    )
                    for out_key, src_key in nr_key_map:
                        metrics[out_key].append(float(nr.get(src_key, float("nan"))))
                except Exception:
                    if not nr_warned:
                        print(
                            f"[WARN] Failed to compute optional no-reference TGC metrics during "
                            f"{resolved_eval_name}."
                        )
                        nr_warned = True
                    for key in nr_keys:
                        metrics[key].append(float("nan"))

        # Perceptual similarity (if available)
        if perceptual_loss_fn is not None:
            pred_perceptual = perceptual_loss_fn(pred, good_eval).item()
            metrics["Perceptual"].append(pred_perceptual)
            if export_bad_reference_metrics:
                bad_perceptual = perceptual_loss_fn(bad_eval, good_eval).item()
                metrics["Bad_Perceptual"].append(bad_perceptual)
                if export_delta_metrics:
                    metrics["Delta_Perceptual"].append(bad_perceptual - pred_perceptual)

    # Compute averages
    results = {}
    for key, values in metrics.items():
        if len(values) > 0:
            results[key] = sum(values) / len(values)

    if compute_clip_tgc:
        clip_eval_out_dir = None
        if metrics_out_dir is not None:
            clip_eval_out_dir = os.path.join(metrics_out_dir, "tgc_eval")
        clip_metrics = _compute_tgc_clip_eval_metrics(
            cfg,
            epoch=epoch,
            generated_frames=clip_generated_frames,
            reference_frames=clip_reference_frames,
            eval_cfg=eval_cfg,
            eval_name=resolved_eval_name,
            out_dir=clip_eval_out_dir,
            epoch_tag=clip_epoch_tag,
        )
        results.update(clip_metrics)

        if export_bad_reference_metrics and clip_bad_frames:
            bad_epoch_tag = (
                f"{clip_epoch_tag}_bad_input"
                if str(clip_epoch_tag or "").strip()
                else "bad_input"
            )
            bad_clip_metrics = _compute_tgc_clip_eval_metrics(
                cfg,
                epoch=epoch,
                generated_frames=clip_bad_frames,
                reference_frames=clip_reference_frames,
                eval_cfg=eval_cfg,
                eval_name=f"{resolved_eval_name}_bad_input",
                out_dir=clip_eval_out_dir,
                epoch_tag=bad_epoch_tag,
            )
            clip_lower_better_keys = (
                "TGCClip_ref_l1",
                "TGCClip_ref_hist_wasserstein",
                "TGCClip_ref_hist_wasserstein_depth_mean",
                "TGCClip_ref_hist_wasserstein_depth_std",
                "TGCClip_fid",
                "TGCClip_frechet_distance",
                "TGCClip_kid",
                "TGCClip_temporal_mad_mean",
                "TGCClip_temporal_profile_l1_mean",
                "TGCClip_temporal_lpips_mean",
            )
            clip_higher_better_keys = (
                "TGCClip_ref_nmi",
                "TGCClip_ref_cwssim",
            )

            for key in clip_lower_better_keys + clip_higher_better_keys:
                if key in bad_clip_metrics:
                    results[f"Bad_{key}"] = bad_clip_metrics[key]

            if export_delta_metrics:
                for key in clip_lower_better_keys:
                    if key in clip_metrics and key in bad_clip_metrics:
                        results[f"Delta_{key}"] = bad_clip_metrics[key] - clip_metrics[key]
                for key in clip_higher_better_keys:
                    if key in clip_metrics and key in bad_clip_metrics:
                        results[f"Delta_{key}"] = clip_metrics[key] - bad_clip_metrics[key]

    if measure_inference_time and metrics_out_dir is not None and inference_sample_rows:
        inference_csv_path = _write_inference_time_samples(
            out_dir=metrics_out_dir,
            eval_name=resolved_eval_name,
            rows=inference_sample_rows,
        )
        if inference_csv_path:
            print(f"Saved {resolved_eval_name} inference-time samples to:")
            print(" ", inference_csv_path)

    return results

def run_single_training(cfg, cfg_path=None, data_root=None):
    cfg = deepcopy(cfg or {})
    model_cfg = cfg.setdefault("model", {})
    model_cfg["in_ch"] = _resolve_model_input_channels(cfg)
    model_cfg.setdefault("use_depth_channel", bool(model_cfg["in_ch"] > 1))
    
    # Initialize history with ALL possible metrics
    history = {
        "train_G": [], "train_D": [],  # Training losses
        # Reconstruction metrics
        "L1": [], "PatchL1": [], "Perceptual": [], 
        # Similarity metrics
        "SSIM": [], "PSNR": [], "GradCorr": [], "Histogram": [],
        "MaskedL1": [], "MaskedSSIM": [],
        "NMI": [], "AnatomyNMI": [], "AnatomyGradCorr": [],
        "AnatomyNMI_Input": [], "AnatomyNMI_Target": [],
        "AnatomyGradCorr_Input": [], "AnatomyGradCorr_Target": [],
        "AnatomyMaskCoverage": [],
        "HistWD": [], "HistWDImprove": [],
        "HistWDDepth": [], "HistWDDepthImprove": [],
        "TemporalSeqMAD": [], "TemporalSeqProfileL1": [],
        # TGC-specific validation metrics
        "TGCImprove": [], "TGCProfileErr": [],
        "TGCProfileCorr": [], "TGCMonoViolation": [], "TGCMonoViolationRate": [],
        # Gain-GT fidelity metrics
        "GainGT_MAE": [], "GainGT_RMSE": [], "GainGT_LogMAE": [], "GainGT_LogRMSE": [],
        "GainGT_ProfileErr": [], "GainGT_ProfileCorr": [],
        "GainGT_ProfileSlopeErr": [], "GainGT_ProfileCurvErr": [],
        "GainDelta_MAE": [],
        # Optional no-reference clip metrics
        "NR_U_cov": [],
        "NR_log_slope": [],
        "NR_U_low": [],
        "NR_enl_mean": [],
        "NR_glcm_homogeneity_mean": [],
        "NR_speckle_contrast_mean": [],
        "NR_dark_fraction": [],
        # Clip-level tgc_eval.py-compatible metrics
        "TGCClip_U_cov": [],
        "TGCClip_log_slope": [],
        "TGCClip_U_low": [],
        "TGCClip_enl_mean": [],
        "TGCClip_glcm_homogeneity_mean": [],
        "TGCClip_speckle_contrast_mean": [],
        "TGCClip_dark_fraction": [],
        "TGCClip_ref_l1": [],
        "TGCClip_ref_hist_wasserstein": [],
        "TGCClip_ref_nmi": [],
        "TGCClip_ref_cwssim": [],
        "TGCClip_ref_hist_wasserstein_depth_mean": [],
        "TGCClip_ref_hist_wasserstein_depth_std": [],
        "TGCClip_fid": [],
        "TGCClip_frechet_distance": [],
        "TGCClip_kid": [],
        "TGCClip_wasserstein_top_bottom_mean": [],
        "TGCClip_temporal_profile_l1_mean": [],
        "TGCClip_temporal_mad_mean": [],
        "TGCClip_temporal_lpips_mean": [],
        "TGCClip_frame_count": [],
        # Component losses (if available)
        "edge_loss": [], "illum_smooth": [], "gain_tv": [], "residual": [],
        "g_t": [], "g_t_profile": []
    }
    

    # Save a copy of the config to the output directory
    os.makedirs(cfg["save"]["out_dir"], exist_ok=True)
    os.makedirs(os.path.join(cfg["save"]["out_dir"],"samples"), exist_ok=True)
    os.makedirs(os.path.join(cfg["save"]["out_dir"],"checkpoints"), exist_ok=True)
    print("Epoch logs will be written to:")
    print(" ", os.path.join(cfg["save"]["out_dir"], "epoch_log.csv"))
    print(" ", os.path.join(cfg["save"]["out_dir"], "epoch_log.jsonl"))
    with open(os.path.join(cfg["save"]["out_dir"], "config_used.yaml"), "w") as f:
        yaml.dump(cfg, f)

    if data_root is not None:
        cfg["data"]["root"] = data_root

    set_seed(cfg["seed"])
    device = torch.device(
        cfg["device"]
        if torch.cuda.is_available() and cfg["device"] == "cuda"
        else "cpu"
    )

    aug_cfg = _build_aug_cfg(cfg)
    data_cfg = cfg.get("data", {}) or {}
    raw_test_cfg = cfg.get("test", {}) or {}
    test_cfg = raw_test_cfg if isinstance(raw_test_cfg, dict) else {}

    tr_neighbor_mode, tr_bad_neighbor_prob = _resolve_paired_neighbor_cfg(cfg, "train")
    va_neighbor_mode, va_bad_neighbor_prob = _resolve_paired_neighbor_cfg(cfg, "val")
    te_neighbor_mode, te_bad_neighbor_prob = _resolve_paired_neighbor_cfg(cfg, "test")
    print(
        f"[INFO] paired neighbor mode train={tr_neighbor_mode} (p_bad={tr_bad_neighbor_prob:.2f}) | "
        f"val={va_neighbor_mode} (p_bad={va_bad_neighbor_prob:.2f}) | "
        f"test={te_neighbor_mode} (p_bad={te_bad_neighbor_prob:.2f})"
    )

    # Datasets
    tr_ds = WindowDataset(
        cfg["data"]["root"],
        cfg["data"]["split_train"],
        cfg["data"]["win"],
        cfg["data"]["height"],
        cfg["data"]["width"],
        cfg["degrade"],
        cfg["data"]["synth_identity_prob"],
        augment_cfg=aug_cfg,
        register_pairs=cfg.get("data", {}).get("register_pairs", False),
        paired_neighbor_mode=tr_neighbor_mode,
        paired_bad_neighbor_prob=tr_bad_neighbor_prob,
    )
    va_ds = WindowDataset(
        cfg["data"]["root"],
        cfg["data"]["split_val"],
        cfg["data"]["win"],
        cfg["data"]["height"],
        cfg["data"]["width"],
        cfg["degrade"],
        cfg["data"]["synth_identity_prob"],
        augment_cfg=aug_cfg,
        register_pairs=cfg.get("data", {}).get("register_pairs", False),
        paired_neighbor_mode=va_neighbor_mode,
        paired_bad_neighbor_prob=va_bad_neighbor_prob,
    )

    test_split = str(data_cfg.get("split_test", "") or "").strip()
    test_eval_requested = bool(test_cfg.get("enabled", bool(test_split)))
    test_metrics_subdir = str(test_cfg.get("metrics_dir", "test") or "").strip() or "test"
    test_eval_every_epoch = bool(test_cfg.get("eval_every_epoch", True))
    test_eval_interval = max(1, int(test_cfg.get("eval_interval", 1)))
    test_per_epoch_subdir = str(test_cfg.get("per_epoch_metrics_dir", "by_epoch") or "").strip() or "by_epoch"
    val_cfg = cfg.get("val", {}) or {}
    val_metrics_subdir = str(val_cfg.get("metrics_dir", "val") or "").strip() or "val"
    val_per_epoch_subdir = str(val_cfg.get("per_epoch_metrics_dir", "by_epoch") or "").strip() or "by_epoch"
    te_ds = None
    if test_eval_requested:
        if not test_split:
            print("[WARN] Test evaluation is enabled but data.split_test is empty. Skipping test split.")
            test_eval_requested = False
        else:
            test_split_dir = os.path.join(cfg["data"]["root"], "windows", test_split)
            if not os.path.isdir(test_split_dir):
                print(
                    f"[WARN] Test split directory does not exist: {test_split_dir}. "
                    "Skipping final test evaluation."
                )
            else:
                try:
                    te_ds = WindowDataset(
                        cfg["data"]["root"],
                        test_split,
                        cfg["data"]["win"],
                        cfg["data"]["height"],
                        cfg["data"]["width"],
                        cfg["degrade"],
                        cfg["data"]["synth_identity_prob"],
                        augment_cfg=aug_cfg,
                        register_pairs=cfg.get("data", {}).get("register_pairs", False),
                        paired_neighbor_mode=te_neighbor_mode,
                        paired_bad_neighbor_prob=te_bad_neighbor_prob,
                    )
                except Exception as exc:
                    print(f"[WARN] Could not initialize test split '{test_split}': {exc}")
                    te_ds = None

    # require only paired samples (optional)
    if cfg.get("data", {}).get("paired_only", False):
        # WindowDataset must expose .samples as list of dicts (mode: 'paired'|'unpaired_good'|'unpaired_bad')
        if hasattr(tr_ds, "samples"):
            tr_ds.samples = [s for s in tr_ds.samples if s.get("mode") == "paired"]
        if hasattr(va_ds, "samples"):
            va_ds.samples = [s for s in va_ds.samples if s.get("mode") == "paired"]
        if te_ds is not None and hasattr(te_ds, "samples"):
            te_ds.samples = [s for s in te_ds.samples if s.get("mode") == "paired"]

    if te_ds is not None and len(te_ds) == 0:
        print(f"[WARN] Test split '{test_split}' has no samples after filtering. Skipping test evaluation.")
        te_ds = None

    if te_ds is not None:
        print("Train samples:", len(tr_ds), "Val samples:", len(va_ds), "Test samples:", len(te_ds))
    else:
        print("Train samples:", len(tr_ds), "Val samples:", len(va_ds))

    sampler = SceneBalancedSampler(tr_ds, num_samples=len(tr_ds), shuffle=True)
    tr_ld = DataLoader(
        tr_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        sampler=sampler,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=cfg["device"] == "cuda" and torch.cuda.is_available(),
        drop_last=True,
    )
    va_ld = DataLoader(
        va_ds, batch_size=1, shuffle=False, num_workers=cfg["train"]["num_workers"]
    )
    te_ld = (
        DataLoader(te_ds, batch_size=1, shuffle=False, num_workers=cfg["train"]["num_workers"])
        if te_ds is not None
        else None
    )
    val_out_dir = os.path.join(cfg["save"]["out_dir"], val_metrics_subdir)
    val_per_epoch_out_dir = os.path.join(val_out_dir, val_per_epoch_subdir)
    test_out_dir = os.path.join(cfg["save"]["out_dir"], test_metrics_subdir)
    test_per_epoch_out_dir = os.path.join(test_out_dir, test_per_epoch_subdir)
    final_val_values_csv = None
    final_test_values_csv = None
    last_val_metrics = {}
    final_test_metrics = {}
    if te_ld is not None and not test_eval_every_epoch:
        print("[INFO] Overriding test.eval_every_epoch=False -> True to evaluate test split every epoch.")
        test_eval_every_epoch = True
    if te_ld is not None and test_eval_every_epoch and test_eval_interval != 1:
        print(
            f"[INFO] Overriding test.eval_interval={test_eval_interval} -> 1 "
            "to evaluate test split every epoch."
        )
        test_eval_interval = 1
    if te_ld is not None and test_eval_every_epoch:
        print(
            f"[INFO] Per-epoch test evaluation enabled "
            f"(interval={test_eval_interval}, out_dir={test_per_epoch_out_dir})"
        )

    # Models: choose architecture by config
    model_type = cfg["model"].get("type", "default")
    model_in_ch = _resolve_model_input_channels(cfg)
    if model_type == "physics_gain":
        G = PhysicsGainGenerator(in_ch=model_in_ch, base=32).to(device)
    elif model_type == "geogain":
        geometry_mode = _resolve_tgc_geometry(cfg)
        G = GeoGainNet(
            in_ch=model_in_ch,
            win=cfg["model"].get("win", cfg["data"].get("win", 5)),
            base_ch=cfg["model"].get("base_ch", 24),
            width_mult=float(cfg["model"].get("width_mult", 1.0)),
            gain_min=cfg.get("train", {}).get("gain_min", 0.6),
            gain_max=cfg.get("train", {}).get("gain_max", 1.6),
            tgc_geometry=geometry_mode,
            strict_gain_path=cfg.get("train", {}).get("strict_gain_path", True),
            profile_bins=int(cfg.get("train", {}).get("gain_profile_bins", 8)),
            residual_downsample=int(cfg.get("train", {}).get("gain_residual_downsample", 8)),
            log_gain_min=float(cfg.get("train", {}).get("gain_log_min", -0.6)),
            log_gain_max=float(cfg.get("train", {}).get("gain_log_max", 0.6)),
            residual_log_gain_max=float(cfg.get("train", {}).get("gain_residual_log_max", 0.20)),
            non_strict_refine=bool(cfg.get("train", {}).get("gain_non_strict_refine", False)),
            refine_scale=float(cfg.get("train", {}).get("gain_refine_scale", 0.02)),
            curved_mask_quantile=float(cfg.get("train", {}).get("curved_mask_quantile", 0.08)),
            curved_mask_smooth_kernel=int(cfg.get("train", {}).get("curved_mask_smooth_kernel", 7)),
            curved_mask_min_threshold=float(cfg.get("train", {}).get("curved_mask_min_threshold", 1.0 / 255.0)),
            curved_mask_dilate_kernel=int(cfg.get("train", {}).get("curved_mask_dilate_kernel", 5)),
            curved_mask_erode_kernel=int(cfg.get("train", {}).get("curved_mask_erode_kernel", 3)),
        ).to(device)
    elif model_type == "pix2pix":
        if Pix2PixGenerator is None:
            raise RuntimeError("models/pix2pix.py missing or failed to import.")
        pix_cfg = cfg.get("pix2pix", {})
        G = Pix2PixGenerator(
            in_ch=model_in_ch,
            out_ch=1,
            ngf=pix_cfg.get("ngf", 64),
            bilinear=pix_cfg.get("bilinear", True),
            predict_residual=pix_cfg.get("predict_residual", True),
            residual_scale=pix_cfg.get("residual_scale", 0.2),
        ).to(device)
    else:
        # default / original generator
        gain_tgc_bias = _resolve_gain_tgc_bias(cfg)
        geometry_mode = _resolve_tgc_geometry(cfg)
        print(f"[INFO] gain_tgc_bias={gain_tgc_bias:.4f} (tgc_geometry={geometry_mode})")
        G = Generator(
            in_ch=model_in_ch,
            base=cfg["model"]["base_ch"],
            win=cfg["model"]["win"],
            heads=cfg["model"]["heads"],
            dim_attn=cfg["model"]["dim_attn"],
            use_skips=cfg["model"].get("use_skips", True),
            residual_scale=cfg.get("train",{}).get("residual_scale", 0.12),
            predict_gain=cfg.get("train", {}).get("predict_gain", False),
            gain_min=cfg.get("train", {}).get("gain_min", 0.6),
            gain_max=cfg.get("train", {}).get("gain_max", 1.6),
            blend_policy=cfg.get("train", {}).get("blend_policy", 0.15),
            enforce_vertical_illum=cfg["model"].get("enforce_vertical_illum", False),
            hf_preserve=cfg["train"].get("hf_preserve", 0.25),
            residual_clip=cfg["train"].get("residual_clip", 0.10),
            strict_gain_path=cfg.get("train", {}).get("strict_gain_path", True),
            gain_tgc_bias=gain_tgc_bias,
            gain_profile_smooth_kernel=cfg.get("train", {}).get("gain_profile_smooth_kernel", 25),
            gain_map_smooth_kernel=cfg.get("train", {}).get("gain_map_smooth_kernel", 7),
        ).to(device)

    D = PatchDiscriminator(in_ch=1, base=cfg["model"]["base_ch"]).to(device)

    perceptual_loss_fn = None
    if cfg["loss"].get("use_perceptual", True):
        # By default use only the earliest VGG layer to reduce hallucination risk
        p_layers = cfg["loss"].get("perceptual_layers", ['relu1_2'])
        p_weights = cfg["loss"].get("perceptual_layer_weights", None)
        perceptual_loss_fn = PerceptualLoss(device=device, layer_names=p_layers, layer_weights=p_weights)

    # Optims
    if not cfg['train'].get('weight_decay', None):
        cfg['train']['weight_decay'] = 1e-4
    g_opt = optim.AdamW(
        G.parameters(),
        lr=cfg['train']['lr_g'],
        betas=(cfg['train']['beta1'], cfg['train']['beta2']),
        weight_decay=cfg['train']['weight_decay']
    )
    d_opt = optim.AdamW(
        D.parameters(),
        lr=cfg["train"]["lr_d"],
        betas=(cfg["train"]["beta1"], cfg["train"]["beta2"]),
        weight_decay=cfg["train"].get("weight_decay", 0.0)
    )
    # scheduler: reduce lr on plateau based on validation metric
    g_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(g_opt, mode='min', factor=0.5, patience=3)
    _print_weight_snapshot(cfg)

    # ema (optional) -- keep a copy of G weights for evaluation
    use_ema = cfg['train'].get('use_ema', True)
    if use_ema:
        ema_G = deepcopy(G)
        ema_decay = cfg['train'].get('ema_decay', 0.999)
    else:
        ema_G = None
        ema_decay = None

    # small probability of label flip for discriminator (stabilize tiny dataset)
    label_flip_prob = cfg['train'].get('label_flip_prob', 0.03)

    # Train/validate
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        lr_g_start = _get_scheduler_lr(g_scheduler, g_opt)
        lr_d = _get_optimizer_lr(d_opt)
        w_adv = _resolve_adv_weight(cfg, epoch)
        print(
            f"\nEpoch {epoch}/{cfg['train']['epochs']} | "
            f"lr_g={lr_g_start:.2e} lr_d={lr_d:.2e} w_adv={w_adv:.3g}"
        )
        losses_dict, d_loss = train_epoch(
            cfg, tr_ld, G, D, g_opt, d_opt, device, epoch=epoch,
            ema_G=ema_G, ema_decay=ema_decay, label_flip_prob=label_flip_prob, perceptual_loss_fn=perceptual_loss_fn
        )
        model_for_eval = ema_G if (use_ema and ema_G is not None) else G
        metrics = {}
        test_metrics = {}
        scheduler_metric = None
        scheduler_reduced = None
        if epoch % cfg["save"]["ckpt_interval"] == 0:
            metrics = validate(
                cfg,
                va_ld,
                model_for_eval,
                device,
                perceptual_loss_fn,
                epoch=epoch,
                eval_cfg_key="val",
                eval_name="val",
            )
            last_val_metrics = dict(metrics)
            
            # Append ALL metrics to history
            for metric_name, metric_value in metrics.items():
                history.setdefault(metric_name, []).append(metric_value)

            # Store component losses in history
            history["train_G"].append(losses_dict['total'])
            history["train_D"].append(d_loss)
            # Store other losses if available
            for loss_name, loss_value in losses_dict.items():
                if loss_name not in ['total', 'd_loss']:
                    history.setdefault(loss_name, []).append(loss_value)

            print(f"Epoch {epoch} Train:")
            print(f"  total={losses_dict['total']:.4f} | d_loss={d_loss:.4f}")
            avg_terms = {k: v for k, v in losses_dict.items() if k not in {"total", "d_loss"}}
            top_terms, dominant_term = _top_loss_terms(avg_terms, top_k=8)
            if top_terms:
                print("  terms: " + " | ".join(top_terms))
            for hint in _loss_balance_hints(avg_terms, d_loss, w_adv, dominant_term):
                print("  hint:", hint)

            print(f"Epoch {epoch} Metrics:")
            for name, value in sorted(metrics.items()):
                print(f"  {name}: {value:.4f}")
            val_json_path, val_csv_path = _write_scalar_metrics(
                val_per_epoch_out_dir,
                f"val_metrics_e{epoch:04d}",
                metrics,
            )
            print("  saved val metrics:")
            print("   ", val_json_path)
            print("   ", val_csv_path)

            # Step scheduler on TGC-focused validation quality (lower is better).
            scheduler_metric = metrics.get("TGCProfileErr", metrics.get("PatchL1", metrics.get("L1")))
            lr_before = _get_scheduler_lr(g_scheduler, g_opt)
            g_scheduler.step(scheduler_metric)
            lr_after = _get_scheduler_lr(g_scheduler, g_opt)
            scheduler_reduced = lr_after < lr_before
            sched_state = "reduced" if scheduler_reduced else "unchanged"
            print(
                f"  scheduler: metric={scheduler_metric:.4f} | "
                f"lr_g {lr_before:.2e} -> {lr_after:.2e} ({sched_state})"
            )

            # save checkpoint
            os.makedirs(os.path.join(cfg["save"]["out_dir"],"checkpoints"), exist_ok=True)
            ckpt_path = os.path.join(cfg["save"]["out_dir"], "checkpoints", f"ckpt_e{epoch:04d}.pt")
            # Save checkpoint including EMA weights
            ckpt_payload = {
                "epoch": epoch,
                "G": G.state_dict(),
                "ema_G": (ema_G.state_dict() if (use_ema and ema_G is not None) else None),
                "metrics": metrics,
                "generator_type": model_type,
            }
            if model_type == "geogain":
                ckpt_payload["geogain_hparams"] = {
                    "in_ch": int(model_in_ch),
                    "win": int(cfg["model"].get("win", cfg["data"].get("win", 5))),
                    "tgc_geometry": _resolve_tgc_geometry(cfg),
                    "strict_gain_path": bool(cfg.get("train", {}).get("strict_gain_path", True)),
                    "gain_min": float(cfg.get("train", {}).get("gain_min", 0.6)),
                    "gain_max": float(cfg.get("train", {}).get("gain_max", 1.6)),
                    "profile_bins": int(cfg.get("train", {}).get("gain_profile_bins", 8)),
                    "residual_downsample": int(cfg.get("train", {}).get("gain_residual_downsample", 8)),
                    "log_gain_min": float(cfg.get("train", {}).get("gain_log_min", -0.6)),
                    "log_gain_max": float(cfg.get("train", {}).get("gain_log_max", 0.6)),
                    "residual_log_gain_max": float(cfg.get("train", {}).get("gain_residual_log_max", 0.20)),
                    "non_strict_refine": bool(cfg.get("train", {}).get("gain_non_strict_refine", False)),
                    "refine_scale": float(cfg.get("train", {}).get("gain_refine_scale", 0.02)),
                    "curved_mask_quantile": float(cfg.get("train", {}).get("curved_mask_quantile", 0.08)),
                    "curved_mask_smooth_kernel": int(cfg.get("train", {}).get("curved_mask_smooth_kernel", 7)),
                    "curved_mask_min_threshold": float(
                        cfg.get("train", {}).get("curved_mask_min_threshold", 1.0 / 255.0)
                    ),
                    "curved_mask_dilate_kernel": int(cfg.get("train", {}).get("curved_mask_dilate_kernel", 5)),
                    "curved_mask_erode_kernel": int(cfg.get("train", {}).get("curved_mask_erode_kernel", 3)),
                }
            torch.save(ckpt_payload, ckpt_path)

            # Save multiple samples from validation (num_samples from config or default 4)
            num_samples = cfg.get("save", {}).get("num_samples", 4)
            sample_path = os.path.join(
                cfg["save"]["out_dir"], "samples", "sample", f"sample_epoch{epoch:04d}.png"
            )
            save_samples_grid(
                cfg,
                epoch,
                va_ld,
                model_for_eval,
                device,
                sample_path,
                num_samples=num_samples
            )
            if bool(cfg.get("train", {}).get("paired_quality_visualize", True)):
                paired_vis_dir = os.path.join(cfg["save"]["out_dir"], "samples", "paired_quality")
                paired_trip_path = os.path.join(
                    paired_vis_dir,
                    f"paired_triplets_epoch{epoch:04d}.png",
                )
                paired_plot_path = os.path.join(
                    paired_vis_dir,
                    f"paired_metrics_epoch{epoch:04d}.png",
                )
                save_paired_quality_comparison_visuals(
                    cfg,
                    epoch,
                    va_ld,
                    model_for_eval,
                    device,
                    paired_trip_path,
                    paired_plot_path,
                    num_samples=num_samples,
                    max_batches=int(
                        cfg.get("train", {}).get(
                            "paired_quality_vis_max_batches",
                            cfg.get("train", {}).get("degradation_gt_vis_max_batches", 128),
                        )
                    ),
                    verbose=True,
                )
                try:
                    val_epoch_tag = f"e{epoch:04d}"
                    val_paired_dir = os.path.join(val_per_epoch_out_dir, val_epoch_tag, "paired_quality")
                    val_boxplot_path = os.path.join(
                        val_paired_dir,
                        "paired_metrics_diff_boxplot_val.png",
                    )
                    val_boxplot_faceted_path = os.path.join(
                        val_paired_dir,
                        "paired_metrics_diff_boxplot_val_faceted.png",
                    )
                    val_boxplot_relative_path = os.path.join(
                        val_paired_dir,
                        "paired_metrics_diff_boxplot_val_relative.png",
                    )
                    val_boxplot_relative_faceted_path = os.path.join(
                        val_paired_dir,
                        "paired_metrics_diff_boxplot_val_relative_faceted.png",
                    )
                    val_boxplot_values_path = os.path.join(
                        val_paired_dir,
                        "paired_metrics_diff_boxplot_val_values.csv",
                    )
                    val_boxplot_values_summary_path = os.path.join(
                        val_paired_dir,
                        "paired_metrics_diff_boxplot_val_values_summary.json",
                    )
                    if save_paired_quality_diff_boxplot(
                        cfg,
                        loader=va_ld,
                        G=model_for_eval,
                        device=device,
                        out_path=val_boxplot_path,
                        out_path_faceted=val_boxplot_faceted_path,
                        out_path_relative=val_boxplot_relative_path,
                        out_path_relative_faceted=val_boxplot_relative_faceted_path,
                        values_out_path=val_boxplot_values_path,
                        values_summary_out_path=val_boxplot_values_summary_path,
                        eval_cfg_key="val",
                        max_batches=int(cfg.get("train", {}).get("paired_quality_diff_max_batches", 0)),
                        verbose=True,
                    ):
                        print("  saved val paired-quality diff boxplots:")
                        print("   ", val_boxplot_path)
                        print("   ", val_boxplot_faceted_path)
                        print("   ", val_boxplot_relative_path)
                        print("   ", val_boxplot_relative_faceted_path)
                        print("   ", val_boxplot_values_path)
                        print("   ", val_boxplot_values_summary_path)
                except Exception as exc:
                    print(f"[WARN] Failed to generate per-epoch val paired-quality diff boxplots: {exc}")
            if cfg["train"].get("predict_gain", False):
                gain_path = os.path.join(
                    cfg["save"]["out_dir"],
                    "samples",
                    "gain",
                    f"gain_epoch{epoch:04d}.png",
                )
                save_gain_samples_grid(
                    cfg,
                    epoch,
                    va_ld,
                    model_for_eval,
                    device,
                    gain_path,
                    num_samples=num_samples,
                    verbose=True,
                )

                if bool(cfg.get("train", {}).get("degradation_gt_visualize", True)):
                    gt_maps_path = os.path.join(
                        cfg["save"]["out_dir"],
                        "samples",
                        "gain_gt",
                        f"gain_gt_maps_epoch{epoch:04d}.png",
                    )
                    gt_plots_path = os.path.join(
                        cfg["save"]["out_dir"],
                        "samples",
                        "gain_gt",
                        f"gain_gt_plots_epoch{epoch:04d}.png",
                    )
                    save_gain_gt_comparison_visuals(
                        cfg,
                        epoch,
                        va_ld,
                        model_for_eval,
                        device,
                        gt_maps_path,
                        gt_plots_path,
                        num_samples=_resolve_degradation_gt_vis_num_samples(
                            cfg, vis_split="val", fallback=num_samples
                        ),
                        max_batches=int(cfg.get("train", {}).get("degradation_gt_vis_max_batches", 128)),
                        verbose=True,
                        vis_split="val",
                    )

            # --- save discriminator activations for one validation sample (real + pred) ---
            try:
                sample_iter = iter(va_ld)
                sample_batch = next(sample_iter)
                frames_s = sample_batch["frames"].to(device)
                bad_s = sample_batch["bad_center"].to(device)
                good_s = sample_batch["good_center"].to(device)

                frames_in_s, _ = _build_generator_input(frames_s, bad_s, cfg)

                pred_s_raw, aux_s = _extract_pred_and_aux(G(frames_in_s))
                pred_s, _ = _resolve_effective_output(cfg, pred_s_raw, aux_s, bad_s)

                if pred_s is not None:
                    # ensure shapes [B,C,H,W]
                    if pred_s.dim() == 3:
                        pred_s = pred_s.unsqueeze(1)
                    if good_s.dim() == 3:
                        good_s = good_s.unsqueeze(1)

                    act_out_dir = os.path.join(cfg["save"]["out_dir"], "activations")
                    save_discriminator_activations(epoch, D, {"real": good_s, "fake": pred_s}, act_out_dir, max_ch=16)
            except Exception as e:
                print("Warning: could not save discriminator activations:", e)

        if te_ld is not None and test_eval_every_epoch and (epoch % test_eval_interval == 0):
            test_eval_name = f"test_e{epoch:04d}"
            test_epoch_tag = f"e{epoch:04d}"
            test_epoch_dir = os.path.join(test_per_epoch_out_dir, test_epoch_tag)
            print(f"Epoch {epoch} Test:")
            test_metrics = validate(
                cfg,
                te_ld,
                model_for_eval,
                device,
                perceptual_loss_fn,
                epoch=epoch,
                eval_cfg_key="test",
                eval_name=test_eval_name,
                metrics_out_dir=test_per_epoch_out_dir,
                clip_epoch_tag=test_epoch_tag,
            )
            test_json_path, test_csv_path = _write_scalar_metrics(
                test_per_epoch_out_dir,
                f"test_metrics_e{epoch:04d}",
                test_metrics,
            )
            for key in ("L1", "PatchL1", "SSIM", "PSNR", "HistWD", "TGCProfileErr", "TGCImprove", "InferenceTimeMs"):
                if key in test_metrics:
                    print(f"  {key}: {test_metrics[key]:.4f}")
            print("  saved:")
            print("   ", test_json_path)
            print("   ", test_csv_path)
            for metric_name, metric_value in test_metrics.items():
                history.setdefault(f"test_{metric_name}", []).append(metric_value)

            if cfg["train"].get("predict_gain", False) and bool(
                cfg.get("train", {}).get("degradation_gt_visualize", True)
            ):
                try:
                    test_gain_gt_dir = os.path.join(test_epoch_dir, "gain_gt")
                    test_gt_maps_path = os.path.join(test_gain_gt_dir, "gain_gt_maps_test.png")
                    test_gt_plots_path = os.path.join(test_gain_gt_dir, "gain_gt_plots_test.png")
                    if save_gain_gt_comparison_visuals(
                        cfg,
                        epoch=epoch,
                        loader=te_ld,
                        G=model_for_eval,
                        device=device,
                        maps_out_path=test_gt_maps_path,
                        plots_out_path=test_gt_plots_path,
                        num_samples=_resolve_degradation_gt_vis_num_samples(
                            cfg,
                            vis_split="test",
                            fallback=cfg.get("save", {}).get("num_samples", 4),
                        ),
                        max_batches=int(cfg.get("train", {}).get("degradation_gt_vis_max_batches", 128)),
                        verbose=True,
                        vis_split="test",
                    ):
                        print("  saved test gain-GT visualizations:")
                        print("   ", test_gt_maps_path)
                        print("   ", test_gt_plots_path)
                except Exception as exc:
                    print(f"[WARN] Failed to generate per-epoch test gain-GT visualizations: {exc}")

            if bool(cfg.get("train", {}).get("paired_quality_visualize", True)):
                try:
                    test_paired_dir = os.path.join(test_epoch_dir, "paired_quality")
                    test_trip_path = os.path.join(test_paired_dir, "paired_triplets_test.png")
                    test_plot_path = os.path.join(test_paired_dir, "paired_metrics_test.png")
                    test_boxplot_path = os.path.join(test_paired_dir, "paired_metrics_diff_boxplot_test.png")
                    test_boxplot_faceted_path = os.path.join(
                        test_paired_dir, "paired_metrics_diff_boxplot_test_faceted.png"
                    )
                    test_boxplot_relative_path = os.path.join(
                        test_paired_dir, "paired_metrics_diff_boxplot_test_relative.png"
                    )
                    test_boxplot_relative_faceted_path = os.path.join(
                        test_paired_dir, "paired_metrics_diff_boxplot_test_relative_faceted.png"
                    )
                    test_boxplot_values_path = os.path.join(
                        test_paired_dir, "paired_metrics_diff_boxplot_test_values.csv"
                    )
                    test_boxplot_values_summary_path = os.path.join(
                        test_paired_dir, "paired_metrics_diff_boxplot_test_values_summary.json"
                    )
                    if save_paired_quality_comparison_visuals(
                        cfg,
                        epoch=epoch,
                        loader=te_ld,
                        G=model_for_eval,
                        device=device,
                        triplets_out_path=test_trip_path,
                        plots_out_path=test_plot_path,
                        num_samples=cfg.get("save", {}).get("num_samples", 4),
                        max_batches=int(
                            cfg.get("train", {}).get(
                                "paired_quality_vis_max_batches",
                                cfg.get("train", {}).get("degradation_gt_vis_max_batches", 128),
                            )
                        ),
                        verbose=True,
                    ):
                        print("  saved test paired-quality visualizations:")
                        print("   ", test_trip_path)
                        print("   ", test_plot_path)
                    if save_paired_quality_diff_boxplot(
                        cfg,
                        loader=te_ld,
                        G=model_for_eval,
                        device=device,
                        out_path=test_boxplot_path,
                        out_path_faceted=test_boxplot_faceted_path,
                        out_path_relative=test_boxplot_relative_path,
                        out_path_relative_faceted=test_boxplot_relative_faceted_path,
                        values_out_path=test_boxplot_values_path,
                        values_summary_out_path=test_boxplot_values_summary_path,
                        eval_cfg_key="test",
                        max_batches=int(cfg.get("train", {}).get("paired_quality_diff_max_batches", 0)),
                        verbose=True,
                    ):
                        print("  saved test paired-quality diff boxplots:")
                        print("   ", test_boxplot_path)
                        print("   ", test_boxplot_faceted_path)
                        print("   ", test_boxplot_relative_path)
                        print("   ", test_boxplot_relative_faceted_path)
                        print("   ", test_boxplot_values_path)
                        print("   ", test_boxplot_values_summary_path)
                except Exception as exc:
                    print(f"[WARN] Failed to generate per-epoch test paired-quality visualizations: {exc}")

        lr_g_end = _get_scheduler_lr(g_scheduler, g_opt)
        epoch_log_row = _build_epoch_log_row(
            epoch=epoch,
            model_type=model_type,
            w_adv=w_adv,
            lr_g_start=lr_g_start,
            lr_g_end=lr_g_end,
            lr_d=lr_d,
            losses_dict=losses_dict,
            metrics=metrics,
            test_metrics=test_metrics,
            scheduler_metric=scheduler_metric,
            scheduler_reduced=scheduler_reduced,
        )
        _append_epoch_logs(cfg["save"]["out_dir"], epoch_log_row)

    if bool(cfg.get("train", {}).get("paired_quality_visualize", True)):
        try:
            model_for_eval = ema_G if (use_ema and ema_G is not None) else G
            val_paired_dir = os.path.join(val_out_dir, "paired_quality")
            val_boxplot_path = os.path.join(val_paired_dir, "paired_metrics_diff_boxplot_val.png")
            val_boxplot_faceted_path = os.path.join(
                val_paired_dir, "paired_metrics_diff_boxplot_val_faceted.png"
            )
            val_boxplot_relative_path = os.path.join(
                val_paired_dir, "paired_metrics_diff_boxplot_val_relative.png"
            )
            val_boxplot_relative_faceted_path = os.path.join(
                val_paired_dir, "paired_metrics_diff_boxplot_val_relative_faceted.png"
            )
            val_boxplot_values_path = os.path.join(
                val_paired_dir, "paired_metrics_diff_boxplot_val_values.csv"
            )
            val_boxplot_values_summary_path = os.path.join(
                val_paired_dir, "paired_metrics_diff_boxplot_val_values_summary.json"
            )
            if save_paired_quality_diff_boxplot(
                cfg,
                loader=va_ld,
                G=model_for_eval,
                device=device,
                out_path=val_boxplot_path,
                out_path_faceted=val_boxplot_faceted_path,
                out_path_relative=val_boxplot_relative_path,
                out_path_relative_faceted=val_boxplot_relative_faceted_path,
                values_out_path=val_boxplot_values_path,
                values_summary_out_path=val_boxplot_values_summary_path,
                eval_cfg_key="val",
                max_batches=int(cfg.get("train", {}).get("paired_quality_diff_max_batches", 0)),
                verbose=True,
            ):
                final_val_values_csv = val_boxplot_values_path
                print("Saved final validation paired-quality diff boxplots to:")
                print(" ", val_boxplot_path)
                print(" ", val_boxplot_faceted_path)
                print(" ", val_boxplot_relative_path)
                print(" ", val_boxplot_relative_faceted_path)
                print(" ", val_boxplot_values_path)
                print(" ", val_boxplot_values_summary_path)
        except Exception as exc:
            print(f"[WARN] Failed to generate final validation paired-quality boxplots: {exc}")

    if te_ld is not None:
        model_for_eval = ema_G if (use_ema and ema_G is not None) else G
        print("\nRunning final test-set evaluation...")
        test_metrics = validate(
            cfg,
            te_ld,
            model_for_eval,
            device,
            perceptual_loss_fn,
            epoch=None,
            eval_cfg_key="test",
            eval_name="test",
            metrics_out_dir=test_out_dir,
            clip_epoch_tag="final_test",
        )
        test_json_path, test_csv_path = _write_scalar_metrics(
            test_out_dir, "test_metrics", test_metrics
        )
        final_test_metrics = dict(test_metrics)
        print("Final test metrics:")
        for name, value in sorted(test_metrics.items()):
            print(f"  {name}: {value:.4f}")
        print("Saved test metrics to:")
        print(" ", test_json_path)
        print(" ", test_csv_path)
        test_tgc_csv = os.path.join(test_out_dir, "tgc_eval", "tgc_eval_final_test.csv")
        test_inference_csv = os.path.join(test_out_dir, "inference_times_test.csv")
        try:
            test_plot_paths = plot_test_evaluation_summary(
                test_metrics=test_metrics,
                out_dir=test_out_dir,
                tgc_eval_csv=(test_tgc_csv if os.path.isfile(test_tgc_csv) else None),
                inference_time_csv=(
                    test_inference_csv if os.path.isfile(test_inference_csv) else None
                ),
            )
            if test_plot_paths:
                print("Saved test evaluation plots to:")
                for pp in test_plot_paths:
                    print(" ", pp)
        except Exception as exc:
            print(f"[WARN] Failed to generate test evaluation plots: {exc}")

        if cfg["train"].get("predict_gain", False) and bool(
            cfg.get("train", {}).get("degradation_gt_visualize", True)
        ):
            try:
                test_gain_gt_dir = os.path.join(test_out_dir, "gain_gt")
                test_gt_maps_path = os.path.join(test_gain_gt_dir, "gain_gt_maps_test.png")
                test_gt_plots_path = os.path.join(test_gain_gt_dir, "gain_gt_plots_test.png")
                if save_gain_gt_comparison_visuals(
                    cfg,
                    epoch=None,
                    loader=te_ld,
                    G=model_for_eval,
                    device=device,
                    maps_out_path=test_gt_maps_path,
                    plots_out_path=test_gt_plots_path,
                    num_samples=_resolve_degradation_gt_vis_num_samples(
                        cfg,
                        vis_split="test",
                        fallback=cfg.get("save", {}).get("num_samples", 4),
                    ),
                    max_batches=int(cfg.get("train", {}).get("degradation_gt_vis_max_batches", 128)),
                    verbose=True,
                    vis_split="test",
                ):
                    print("Saved test gain-GT visualizations to:")
                    print(" ", test_gt_maps_path)
                    print(" ", test_gt_plots_path)
            except Exception as exc:
                print(f"[WARN] Failed to generate test gain-GT visualizations: {exc}")

        if bool(cfg.get("train", {}).get("paired_quality_visualize", True)):
            try:
                test_paired_dir = os.path.join(test_out_dir, "paired_quality")
                test_trip_path = os.path.join(test_paired_dir, "paired_triplets_test.png")
                test_plot_path = os.path.join(test_paired_dir, "paired_metrics_test.png")
                test_boxplot_path = os.path.join(test_paired_dir, "paired_metrics_diff_boxplot_test.png")
                test_boxplot_faceted_path = os.path.join(
                    test_paired_dir, "paired_metrics_diff_boxplot_test_faceted.png"
                )
                test_boxplot_relative_path = os.path.join(
                    test_paired_dir, "paired_metrics_diff_boxplot_test_relative.png"
                )
                test_boxplot_relative_faceted_path = os.path.join(
                    test_paired_dir, "paired_metrics_diff_boxplot_test_relative_faceted.png"
                )
                test_boxplot_values_path = os.path.join(
                    test_paired_dir, "paired_metrics_diff_boxplot_test_values.csv"
                )
                test_boxplot_values_summary_path = os.path.join(
                    test_paired_dir, "paired_metrics_diff_boxplot_test_values_summary.json"
                )
                if save_paired_quality_comparison_visuals(
                    cfg,
                    epoch=None,
                    loader=te_ld,
                    G=model_for_eval,
                    device=device,
                    triplets_out_path=test_trip_path,
                    plots_out_path=test_plot_path,
                    num_samples=cfg.get("save", {}).get("num_samples", 4),
                    max_batches=int(
                        cfg.get("train", {}).get(
                            "paired_quality_vis_max_batches",
                            cfg.get("train", {}).get("degradation_gt_vis_max_batches", 128),
                        )
                    ),
                    verbose=True,
                ):
                    print("Saved test paired-quality visualizations to:")
                    print(" ", test_trip_path)
                    print(" ", test_plot_path)
                if save_paired_quality_diff_boxplot(
                    cfg,
                    loader=te_ld,
                    G=model_for_eval,
                    device=device,
                    out_path=test_boxplot_path,
                    out_path_faceted=test_boxplot_faceted_path,
                    out_path_relative=test_boxplot_relative_path,
                    out_path_relative_faceted=test_boxplot_relative_faceted_path,
                    values_out_path=test_boxplot_values_path,
                    values_summary_out_path=test_boxplot_values_summary_path,
                    eval_cfg_key="test",
                    max_batches=int(cfg.get("train", {}).get("paired_quality_diff_max_batches", 0)),
                    verbose=True,
                ):
                    final_test_values_csv = test_boxplot_values_path
                    print("Saved test paired-quality diff boxplot to:")
                    print(" ", test_boxplot_path)
                    print(" ", test_boxplot_faceted_path)
                    print(" ", test_boxplot_relative_path)
                    print(" ", test_boxplot_relative_faceted_path)
                    print(" ", test_boxplot_values_path)
                    print(" ", test_boxplot_values_summary_path)
            except Exception as exc:
                print(f"[WARN] Failed to generate test paired-quality visualizations: {exc}")
    elif test_eval_requested:
        print("[WARN] Test evaluation was requested but no usable test split was found.")

    if bool(cfg.get("train", {}).get("paired_quality_visualize", True)):
        if final_val_values_csv is None:
            fallback_val_values = os.path.join(
                val_out_dir, "paired_quality", "paired_metrics_diff_boxplot_val_values.csv"
            )
            if os.path.isfile(fallback_val_values):
                final_val_values_csv = fallback_val_values
        if final_test_values_csv is None:
            fallback_test_values = os.path.join(
                test_out_dir, "paired_quality", "paired_metrics_diff_boxplot_test_values.csv"
            )
            if os.path.isfile(fallback_test_values):
                final_test_values_csv = fallback_test_values

        if final_val_values_csv and final_test_values_csv:
            compare_dir = os.path.join(cfg["save"]["out_dir"], "paired_quality_compare")
            rel_compare_path = os.path.join(
                compare_dir, "paired_metrics_diff_boxplot_test_vs_val_relative.png"
            )
            abs_compare_path = os.path.join(
                compare_dir, "paired_metrics_diff_boxplot_test_vs_val.png"
            )
            rel_ok = save_val_test_side_by_side_boxplot_from_values(
                test_values_csv=final_test_values_csv,
                val_values_csv=final_val_values_csv,
                out_path=rel_compare_path,
                value_type="relative",
                verbose=True,
            )
            abs_ok = save_val_test_side_by_side_boxplot_from_values(
                test_values_csv=final_test_values_csv,
                val_values_csv=final_val_values_csv,
                out_path=abs_compare_path,
                value_type="absolute",
                verbose=True,
            )
            anatomy_labels = {
                "AnatomyGradCorr_Target": "Anatomy GradCorr vs Target",
                "AnatomyNMI_Target": "Anatomy NMI vs Target",
            }
            anatomy_rel_compare_path = os.path.join(
                compare_dir, "paired_metrics_diff_boxplot_test_vs_val_relative_anatomy.png"
            )
            anatomy_abs_compare_path = os.path.join(
                compare_dir, "paired_metrics_diff_boxplot_test_vs_val_anatomy.png"
            )
            anatomy_rel_ok = save_val_test_side_by_side_boxplot_from_values(
                test_values_csv=final_test_values_csv,
                val_values_csv=final_val_values_csv,
                out_path=anatomy_rel_compare_path,
                value_type="relative",
                metric_subset=["AnatomyGradCorr_Target", "AnatomyNMI_Target"],
                display_name_map=anatomy_labels,
                title="Validation vs test anatomy-target improvements",
                verbose=True,
            )
            anatomy_abs_ok = save_val_test_side_by_side_boxplot_from_values(
                test_values_csv=final_test_values_csv,
                val_values_csv=final_val_values_csv,
                out_path=anatomy_abs_compare_path,
                value_type="absolute",
                metric_subset=["AnatomyGradCorr_Target", "AnatomyNMI_Target"],
                display_name_map=anatomy_labels,
                title="Validation vs test anatomy-target improvements",
                verbose=True,
            )
            if rel_ok or abs_ok:
                print("Saved automatic val/test side-by-side paired-quality boxplots to:")
                if rel_ok:
                    print(" ", rel_compare_path)
                if abs_ok:
                    print(" ", abs_compare_path)
            if anatomy_rel_ok or anatomy_abs_ok:
                print("Saved anatomy-only val/test paired-quality boxplots to:")
                if anatomy_rel_ok:
                    print(" ", anatomy_rel_compare_path)
                if anatomy_abs_ok:
                    print(" ", anatomy_abs_compare_path)
        elif test_eval_requested:
            print(
                "[WARN] Skipping automatic val/test side-by-side paired-quality boxplots: "
                "missing final val/test values CSV."
            )

    print("\nGenerating training curves and reports...")
    plot_training_curves(history, cfg["save"]["out_dir"], cfg)

    selected_metric_source = "none"
    selected_metrics = {}
    if final_test_metrics:
        selected_metric_source = "test"
        selected_metrics = dict(final_test_metrics)
    elif last_val_metrics:
        selected_metric_source = "val"
        selected_metrics = dict(last_val_metrics)

    return {
        "cfg_path": cfg_path,
        "out_dir": cfg["save"]["out_dir"],
        "metric_source": selected_metric_source,
        "selected_metrics": selected_metrics,
        "final_test_metrics": dict(final_test_metrics),
        "final_val_metrics": dict(last_val_metrics),
        "history": history,
    }


def _normalize_cli_key(raw_key):
    key = str(raw_key or "").strip()
    while key.startswith("-"):
        key = key[1:]
    return key


def _mapping_to_cli_args(mapping):
    args = []
    for raw_key, raw_value in (mapping or {}).items():
        if raw_value is None:
            continue
        flag = str(raw_key).strip()
        if not flag:
            continue
        if not flag.startswith("-"):
            flag = f"--{flag}"
        if isinstance(raw_value, bool):
            if raw_value:
                args.append(flag)
            continue
        if isinstance(raw_value, (list, tuple)):
            args.append(flag)
            args.extend(str(v) for v in raw_value)
            continue
        args.extend([flag, str(raw_value)])
    return args


def _resolve_local_path(path, anchor_file=None):
    p = os.path.expanduser(str(path))
    if os.path.isabs(p):
        return os.path.normpath(p)
    candidates = []
    if anchor_file:
        base_dir = os.path.dirname(os.path.abspath(anchor_file))
        candidates.append(os.path.normpath(os.path.join(base_dir, p)))
    candidates.append(os.path.normpath(os.path.abspath(p)))
    repo_root = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.normpath(os.path.join(repo_root, p)))
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return candidates[0]


def _load_yaml_file(path):
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be a mapping/dict: {path}")
    return payload


def _finite_float(value):
    try:
        f = float(value)
    except Exception:
        return None
    if not math.isfinite(f):
        return None
    return f


def _summarize_numeric(values):
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return {
        "n": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "median": float(np.median(finite)),
    }


def _within_dir(path, root_dir):
    path_abs = os.path.abspath(path)
    root_abs = os.path.abspath(root_dir)
    try:
        common = os.path.commonpath([path_abs, root_abs])
    except Exception:
        return False
    return common == root_abs


def _prepare_split_dataset(prep_cfg, split_seed, split_ratio, test_ratio, split_data_root):
    prep_cfg = prep_cfg or {}
    prep_kind = str(prep_cfg.get("kind", "")).strip().lower()
    prep_args = prep_cfg.get("args", {}) or {}
    if not isinstance(prep_args, dict):
        raise ValueError("experiment.prep.args must be a mapping/dict")

    repo_root = os.path.dirname(os.path.abspath(__file__))
    prep_script_map = {
        "real_ffmpeg": os.path.join(repo_root, "scripts", "prepare_from_videos_ffmpeg.py"),
        "echonet_curved_pairs": os.path.join(repo_root, "scripts", "prepare_echonet_curved_pairs.py"),
    }
    if prep_kind not in prep_script_map:
        raise ValueError(
            f"Unsupported experiment.prep.kind={prep_kind!r}. "
            "Use 'real_ffmpeg' or 'echonet_curved_pairs'."
        )
    prep_script = prep_script_map[prep_kind]
    if not os.path.isfile(prep_script):
        raise FileNotFoundError(f"Preparation script not found: {prep_script}")

    controlled_keys = {
        "out_dir",
        "split_ratio",
        "test_ratio",
        "seed",
        "generate_test_split",
        "no_test_split",
    }
    pass_through_args = {}
    for k, v in prep_args.items():
        if _normalize_cli_key(k) in controlled_keys:
            continue
        pass_through_args[k] = v

    cmd = [sys.executable, prep_script]
    cmd.extend(_mapping_to_cli_args(pass_through_args))
    cmd.extend(
        [
            "--out_dir",
            str(split_data_root),
            "--split_ratio",
            str(float(split_ratio)),
            "--seed",
            str(int(split_seed)),
        ]
    )

    use_test_split = float(test_ratio) > 0.0
    if prep_kind == "real_ffmpeg":
        if use_test_split:
            cmd.extend(["--generate_test_split", "--test_ratio", str(float(test_ratio))])
    else:  # echonet_curved_pairs
        if use_test_split:
            cmd.extend(["--generate_test_split", "--test_ratio", str(float(test_ratio))])
        else:
            cmd.append("--no_test_split")

    os.makedirs(os.path.dirname(split_data_root), exist_ok=True)
    print("[EXPERIMENT] Preparing split dataset:")
    print(" ", " ".join(cmd))
    prep_proc = subprocess.run(cmd, cwd=repo_root, check=False)
    if prep_proc.returncode != 0:
        raise RuntimeError(
            f"Split preparation failed for seed={split_seed} with return code {prep_proc.returncode}"
        )


def _extract_selected_metrics(run_result):
    metric_source = str(run_result.get("metric_source", "none"))
    raw_metrics = run_result.get("selected_metrics", {}) or {}
    clean_metrics = {}
    for metric_name, metric_value in raw_metrics.items():
        val = _finite_float(metric_value)
        if val is None:
            continue
        clean_metrics[str(metric_name)] = val
    return metric_source, clean_metrics


def _write_csv_rows(path, fieldnames, rows):
    _ensure_parent_dir(path)
    with open(path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def _run_requested_stat_tests(comp_values, model_values, requested_tests):
    rows = []
    if len(comp_values) != len(model_values):
        return rows
    n_pairs = len(comp_values)
    if n_pairs == 0:
        return rows

    for test_name in requested_tests:
        tn = str(test_name).strip().lower()
        stat = None
        p_value = None
        note = ""
        if tn == "paired_t":
            if ttest_rel is None:
                note = "scipy_ttest_rel_unavailable"
            elif n_pairs < 2:
                note = "requires_at_least_2_pairs"
            else:
                try:
                    res = ttest_rel(model_values, comp_values)
                    stat = _finite_float(getattr(res, "statistic", None))
                    p_value = _finite_float(getattr(res, "pvalue", None))
                except Exception as exc:
                    note = f"ttest_failed:{exc}"
        elif tn == "wilcoxon":
            if wilcoxon is None:
                note = "scipy_wilcoxon_unavailable"
            elif n_pairs < 1:
                note = "requires_at_least_1_pair"
            else:
                try:
                    res = wilcoxon(model_values, comp_values)
                    stat = _finite_float(getattr(res, "statistic", None))
                    p_value = _finite_float(getattr(res, "pvalue", None))
                except Exception as exc:
                    note = f"wilcoxon_failed:{exc}"
        else:
            note = "unsupported_test"
        rows.append(
            {
                "test": tn,
                "n_pairs": int(n_pairs),
                "statistic": stat,
                "p_value": p_value,
                "note": note,
            }
        )
    return rows


def _aggregate_experiment_records(records, out_dir, comparator_model, requested_tests):
    os.makedirs(out_dir, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    long_rows = []
    for rec in records:
        for metric_name, metric_value in sorted((rec.get("metrics") or {}).items()):
            long_rows.append(
                {
                    "split_index": rec.get("split_index"),
                    "split_seed": rec.get("split_seed"),
                    "split_tag": rec.get("split_tag"),
                    "model": rec.get("model"),
                    "config_path": rec.get("config_path"),
                    "run_out_dir": rec.get("run_out_dir"),
                    "metric_source": rec.get("metric_source"),
                    "metric": metric_name,
                    "value": metric_value,
                }
            )

    long_csv_path = os.path.join(out_dir, "metrics_long.csv")
    _write_csv_rows(
        long_csv_path,
        [
            "split_index",
            "split_seed",
            "split_tag",
            "model",
            "config_path",
            "run_out_dir",
            "metric_source",
            "metric",
            "value",
        ],
        long_rows,
    )

    all_metric_names = sorted({row["metric"] for row in long_rows})
    wide_rows = []
    for rec in records:
        row = {
            "split_index": rec.get("split_index"),
            "split_seed": rec.get("split_seed"),
            "split_tag": rec.get("split_tag"),
            "model": rec.get("model"),
            "config_path": rec.get("config_path"),
            "run_out_dir": rec.get("run_out_dir"),
            "metric_source": rec.get("metric_source"),
        }
        for metric_name in all_metric_names:
            row[metric_name] = (rec.get("metrics") or {}).get(metric_name)
        wide_rows.append(row)

    wide_csv_path = os.path.join(out_dir, "metrics_wide.csv")
    _write_csv_rows(
        wide_csv_path,
        [
            "split_index",
            "split_seed",
            "split_tag",
            "model",
            "config_path",
            "run_out_dir",
            "metric_source",
        ]
        + all_metric_names,
        wide_rows,
    )

    per_model = defaultdict(lambda: defaultdict(list))
    by_model_split = defaultdict(lambda: defaultdict(dict))
    for rec in records:
        model_name = str(rec.get("model"))
        split_tag = str(rec.get("split_tag"))
        for metric_name, metric_value in (rec.get("metrics") or {}).items():
            val = _finite_float(metric_value)
            if val is None:
                continue
            per_model[model_name][metric_name].append(val)
            by_model_split[model_name][split_tag][metric_name] = val

    model_summary = {}
    for model_name, metric_map in per_model.items():
        model_summary[model_name] = {}
        for metric_name, values in metric_map.items():
            summary = _summarize_numeric(values)
            if summary is not None:
                model_summary[model_name][metric_name] = summary

    pairwise_summary = {}
    paired_test_rows = []
    comparator_map = by_model_split.get(comparator_model, {})
    for model_name, split_map in by_model_split.items():
        if model_name == comparator_model:
            continue
        pair_key = f"{model_name}_minus_{comparator_model}"
        pairwise_summary[pair_key] = {
            "model": model_name,
            "comparator": comparator_model,
            "metric_deltas": {},
            "tests": {},
        }
        shared_splits = sorted(set(split_map.keys()) & set(comparator_map.keys()))
        metric_names = sorted(
            set().union(
                *[set(split_map[s].keys()) for s in shared_splits],
                *[set(comparator_map[s].keys()) for s in shared_splits],
            )
        )
        for metric_name in metric_names:
            comp_values = []
            model_values = []
            for split_tag in shared_splits:
                comp_v = _finite_float(comparator_map.get(split_tag, {}).get(metric_name))
                model_v = _finite_float(split_map.get(split_tag, {}).get(metric_name))
                if comp_v is None or model_v is None:
                    continue
                comp_values.append(comp_v)
                model_values.append(model_v)
            if not comp_values:
                continue
            deltas = np.asarray(model_values, dtype=np.float64) - np.asarray(comp_values, dtype=np.float64)
            delta_summary = _summarize_numeric(deltas.tolist())
            if delta_summary is not None:
                pairwise_summary[pair_key]["metric_deltas"][metric_name] = delta_summary
            test_rows = _run_requested_stat_tests(comp_values, model_values, requested_tests)
            pairwise_summary[pair_key]["tests"][metric_name] = test_rows
            for trow in test_rows:
                paired_test_rows.append(
                    {
                        "model": model_name,
                        "comparator": comparator_model,
                        "metric": metric_name,
                        "test": trow.get("test"),
                        "n_pairs": trow.get("n_pairs"),
                        "statistic": trow.get("statistic"),
                        "p_value": trow.get("p_value"),
                        "note": trow.get("note"),
                        "mean_delta": (delta_summary or {}).get("mean"),
                        "std_delta": (delta_summary or {}).get("std"),
                    }
                )

    paired_csv_path = os.path.join(out_dir, "paired_tests.csv")
    _write_csv_rows(
        paired_csv_path,
        [
            "model",
            "comparator",
            "metric",
            "test",
            "n_pairs",
            "statistic",
            "p_value",
            "note",
            "mean_delta",
            "std_delta",
        ],
        paired_test_rows,
    )

    summary_obj = {
        "generated_at": timestamp,
        "num_run_records": int(len(records)),
        "num_long_rows": int(len(long_rows)),
        "comparator_model": comparator_model,
        "requested_tests": [str(t) for t in requested_tests],
        "models": model_summary,
        "pairwise": pairwise_summary,
        "artifacts": {
            "metrics_long_csv": long_csv_path,
            "metrics_wide_csv": wide_csv_path,
            "paired_tests_csv": paired_csv_path,
        },
    }
    summary_json_path = os.path.join(out_dir, "summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f_json:
        json.dump(summary_obj, f_json, indent=2, ensure_ascii=True)

    md_lines = [
        "# Multi-Split Experiment Summary",
        "",
        f"- Generated at: {timestamp}",
        f"- Comparator model: `{comparator_model}`",
        f"- Total runs: {len(records)}",
        f"- Total metric rows: {len(long_rows)}",
        "",
        "## Model Aggregates",
        "",
    ]
    for model_name in sorted(model_summary.keys()):
        md_lines.append(f"### {model_name}")
        md_lines.append("")
        md_lines.append("| Metric | N | Mean | Std | Min | Max | Median |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for metric_name in sorted(model_summary[model_name].keys()):
            s = model_summary[model_name][metric_name]
            md_lines.append(
                f"| {metric_name} | {s['n']} | {s['mean']:.6g} | {s['std']:.6g} | "
                f"{s['min']:.6g} | {s['max']:.6g} | {s['median']:.6g} |"
            )
        md_lines.append("")

    md_lines.extend(
        [
            "## Pairwise Deltas",
            "",
            "Delta definition: `model - comparator`.",
            "",
        ]
    )
    for pair_key in sorted(pairwise_summary.keys()):
        pobj = pairwise_summary[pair_key]
        md_lines.append(f"### {pobj['model']} vs {pobj['comparator']}")
        md_lines.append("")
        md_lines.append("| Metric | N | Mean Delta | Std Delta | Min | Max | Median |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for metric_name in sorted(pobj["metric_deltas"].keys()):
            s = pobj["metric_deltas"][metric_name]
            md_lines.append(
                f"| {metric_name} | {s['n']} | {s['mean']:.6g} | {s['std']:.6g} | "
                f"{s['min']:.6g} | {s['max']:.6g} | {s['median']:.6g} |"
            )
        md_lines.append("")
        md_lines.append("| Metric | Test | N Pairs | Statistic | P Value | Note |")
        md_lines.append("|---|---|---:|---:|---:|---|")
        for metric_name in sorted(pobj["tests"].keys()):
            for trow in pobj["tests"][metric_name]:
                stat = trow.get("statistic")
                pval = trow.get("p_value")
                stat_s = "" if stat is None else f"{stat:.6g}"
                pval_s = "" if pval is None else f"{pval:.6g}"
                md_lines.append(
                    f"| {metric_name} | {trow.get('test')} | {trow.get('n_pairs')} | "
                    f"{stat_s} | {pval_s} | {trow.get('note', '')} |"
                )
        md_lines.append("")

    summary_md_path = os.path.join(out_dir, "summary.md")
    with open(summary_md_path, "w", encoding="utf-8") as f_md:
        f_md.write("\n".join(md_lines).rstrip() + "\n")

    return {
        "summary_json": summary_json_path,
        "summary_md": summary_md_path,
        "metrics_long_csv": long_csv_path,
        "metrics_wide_csv": wide_csv_path,
        "paired_tests_csv": paired_csv_path,
    }


def run_experiment(controller_cfg, args=None, cfg_path=None):
    cfg = deepcopy(controller_cfg or {})
    exp_cfg = cfg.get("experiment", {}) or {}
    if not bool(exp_cfg.get("enabled", False)):
        raise ValueError("run_experiment called with experiment.enabled=false")

    model_entries = exp_cfg.get("models", []) or []
    if not isinstance(model_entries, list) or len(model_entries) < 2:
        raise ValueError("experiment.models must be a list with at least two model configs")

    num_splits = max(1, int(exp_cfg.get("num_splits", 5)))
    split_start_index = int(exp_cfg.get("split_start_index", 0))
    if split_start_index < 0:
        raise ValueError("experiment.split_start_index must be >= 0")
    base_seed = int(exp_cfg.get("base_seed", cfg.get("seed", 1337)))
    split_ratio = float(exp_cfg.get("split_ratio", 0.8))
    test_ratio = float(exp_cfg.get("test_ratio", 0.1))
    keep_prepared_data = bool(exp_cfg.get("keep_prepared_data", True))
    requested_tests = [str(t) for t in (exp_cfg.get("stats_tests", ["paired_t", "wilcoxon"]) or [])]

    save_cfg = cfg.get("save", {}) or {}
    base_out_dir = str(save_cfg.get("out_dir", "runs/experiment") or "runs/experiment")
    experiment_root = os.path.join(base_out_dir, "experiment")
    os.makedirs(experiment_root, exist_ok=True)
    split_data_parent = os.path.join(experiment_root, "splits")
    split_run_parent = os.path.join(experiment_root, "runs")
    summary_dir = os.path.join(experiment_root, "summary")
    os.makedirs(split_data_parent, exist_ok=True)
    os.makedirs(split_run_parent, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)

    if args is not None and getattr(args, "data_root", None):
        print(
            "[INFO] --data_root is ignored in experiment mode; "
            "each split uses its generated split data root."
        )

    print(
        f"[EXPERIMENT] Running multi-split experiment: num_splits={num_splits}, "
        f"split_start_index={split_start_index}, base_seed={base_seed}, "
        f"split_ratio={split_ratio}, test_ratio={test_ratio}"
    )
    print(f"[EXPERIMENT] Output root: {experiment_root}")

    run_records = []
    for local_split_idx in range(num_splits):
        split_idx = int(split_start_index + local_split_idx)
        split_seed = int(base_seed + split_idx)
        split_tag = f"split_{split_idx + 1:02d}_seed_{split_seed}"
        split_data_root = os.path.join(split_data_parent, split_tag, "derived")
        split_run_root = os.path.join(split_run_parent, split_tag)

        print(f"\n[EXPERIMENT] === {split_tag} ===")
        _prepare_split_dataset(
            prep_cfg=exp_cfg.get("prep", {}) or {},
            split_seed=split_seed,
            split_ratio=split_ratio,
            test_ratio=test_ratio,
            split_data_root=split_data_root,
        )

        for model_idx, model_entry in enumerate(model_entries):
            if not isinstance(model_entry, dict):
                raise ValueError("Each experiment.models item must be a mapping with {name,cfg}")
            model_name = str(
                model_entry.get("name", f"model_{model_idx + 1}")
            ).strip() or f"model_{model_idx + 1}"
            model_cfg_rel = model_entry.get("cfg")
            if not model_cfg_rel:
                raise ValueError(f"experiment.models[{model_idx}] missing cfg path")
            model_cfg_path = _resolve_local_path(model_cfg_rel, anchor_file=cfg_path)
            model_cfg = _load_yaml_file(model_cfg_path)

            run_cfg = deepcopy(model_cfg)
            run_cfg.setdefault("data", {})
            run_cfg["data"]["root"] = split_data_root
            run_cfg["data"]["split_train"] = "train"
            run_cfg["data"]["split_val"] = "val"
            run_cfg["data"]["split_test"] = "test" if test_ratio > 0.0 else ""
            run_cfg["seed"] = int(split_seed)
            run_cfg.setdefault("save", {})
            run_out_dir = os.path.join(split_run_root, model_name)
            run_cfg["save"]["out_dir"] = run_out_dir

            print(
                f"[EXPERIMENT] Training model '{model_name}' "
                f"(cfg={model_cfg_path}) on split={split_tag}"
            )
            run_result = run_single_training(
                cfg=run_cfg,
                cfg_path=model_cfg_path,
                data_root=None,
            )
            metric_source, clean_metrics = _extract_selected_metrics(run_result)
            if not clean_metrics:
                print(
                    f"[WARN] No finite metrics found for model={model_name} split={split_tag} "
                    f"(metric_source={metric_source})."
                )

            run_records.append(
                {
                    "local_split_index": int(local_split_idx),
                    "split_index": int(split_idx),
                    "split_seed": int(split_seed),
                    "split_tag": split_tag,
                    "model": model_name,
                    "config_path": model_cfg_path,
                    "run_out_dir": run_result.get("out_dir", run_out_dir),
                    "metric_source": metric_source,
                    "metrics": clean_metrics,
                }
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not keep_prepared_data:
            split_parent = os.path.join(split_data_parent, split_tag)
            if os.path.isdir(split_parent) and _within_dir(split_parent, split_data_parent):
                shutil.rmtree(split_parent, ignore_errors=True)
                print(f"[EXPERIMENT] Removed prepared split data: {split_parent}")

    comparator_model = str(model_entries[0].get("name", "model_1")).strip() or "model_1"
    aggregate_artifacts = _aggregate_experiment_records(
        records=run_records,
        out_dir=summary_dir,
        comparator_model=comparator_model,
        requested_tests=requested_tests,
    )
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "controller_cfg": cfg_path,
        "num_splits": int(num_splits),
        "split_start_index": int(split_start_index),
        "base_seed": int(base_seed),
        "split_ratio": float(split_ratio),
        "test_ratio": float(test_ratio),
        "keep_prepared_data": bool(keep_prepared_data),
        "records": run_records,
        "aggregate_artifacts": aggregate_artifacts,
    }
    manifest_path = os.path.join(summary_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f_manifest:
        json.dump(manifest, f_manifest, indent=2, ensure_ascii=True)

    print("\n[EXPERIMENT] Completed.")
    print("[EXPERIMENT] Aggregate artifacts:")
    for key, val in aggregate_artifacts.items():
        print(f"  {key}: {val}")
    print(f"  run_manifest: {manifest_path}")
    return {
        "summary_dir": summary_dir,
        "manifest_path": manifest_path,
        "aggregate_artifacts": aggregate_artifacts,
        "run_records": run_records,
    }


def _parse_cli_args():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, default="config/default.yaml")
    ap.add_argument("--data_root", type=str, default=None)
    return ap.parse_args()


def main():
    args = _parse_cli_args()
    cfg = _load_yaml_file(args.cfg)
    exp_cfg = cfg.get("experiment", {}) or {}
    if bool(exp_cfg.get("enabled", False)):
        run_experiment(controller_cfg=cfg, args=args, cfg_path=args.cfg)
    else:
        run_single_training(cfg=cfg, cfg_path=args.cfg, data_root=args.data_root)


if __name__ == "__main__":
    main()
