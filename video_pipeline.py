"""Shared full-video inference and temporal stabilization utilities.

This module is UI-free so it can be used by both CLI and Qt frontends.
"""

from __future__ import annotations

import json
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from models.generator import Generator, PhysicsGainGenerator
from models.geogain import GeoGainNet

try:
    from models.pix2pix import UNetGenerator
except Exception:
    UNetGenerator = None


EPS = 1e-6


def _sanitize_fps(value: float, default: float = 25.0) -> float:
    """Return a valid FPS value with a stable fallback used across readers/writers."""
    if np.isfinite(value) and value > 0:
        return float(value)
    return float(default)


@dataclass
class PostprocessOptions:
    gain_amp: float = 1.0
    gain_gamma: float = 1.0
    blend_to_gain: float = 0.35
    suppress_residual: bool = False
    gain_geometry: str = "model"  # model | auto | linear | sector


@dataclass
class StabilizationOptions:
    enabled: bool = True
    alpha_min: float = 0.12
    alpha_max: float = 0.65
    alpha_base: float = 0.30
    motion_sensitivity: float = 8.0
    gain_min: float = 0.25
    gain_max: float = 4.0
    profile_kernel: int = 9


@dataclass
class VideoInferenceOutput:
    input_frames: np.ndarray  # [N,H,W], float32 [0,1]
    prediction_raw: np.ndarray  # [N,H,W], float32 [0,1]
    prediction_final: np.ndarray  # [N,H,W], float32 [0,1]
    prediction_stabilized: np.ndarray  # [N,H,W], float32 [0,1]
    gain_raw: np.ndarray  # [N,H,W], float32
    gain_stabilized: np.ndarray  # [N,H,W], float32
    motion_mean_abs_diff: np.ndarray  # [N], float32
    alpha_per_frame: np.ndarray  # [N], float32
    temporal_before: Dict[str, float]
    temporal_after: Dict[str, float]
    temporal_improvement: Dict[str, float]


def _to_float01_gray(frame: np.ndarray) -> np.ndarray:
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
        raise ValueError(f"Expected 2D grayscale frame, got {arr.shape}")

    if arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
    elif arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
    else:
        out = arr.astype(np.float32)
        min_v = float(np.min(out))
        max_v = float(np.max(out))
        if max_v > 1.0 or min_v < 0.0:
            if max_v <= 255.0 and min_v >= 0.0:
                out = out / 255.0
            else:
                den = max(max_v - min_v, EPS)
                out = (out - min_v) / den
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _to_bchw_or_none(x: torch.Tensor) -> Optional[torch.Tensor]:
    """Best-effort tensor shape normalization to [B,C,H,W]."""
    if x.dim() == 5 and x.shape[1] == 1:
        return x[:, 0]
    if x.dim() == 4:
        return x
    if x.dim() == 3:
        return x.unsqueeze(1)
    if x.dim() == 2:
        return x.unsqueeze(0).unsqueeze(0)
    return None


def ensure_bchw(x: torch.Tensor) -> torch.Tensor:
    out = _to_bchw_or_none(x)
    if out is None:
        raise RuntimeError(f"Unexpected tensor shape: {tuple(x.shape)}")
    return out


def _normalized_depth_map(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    depth = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype).view(1, 1, height, 1)
    return depth.expand(batch_size, 1, height, width)


def _prepare_model_input(frames_b: torch.Tensor, model_in_ch: int) -> torch.Tensor:
    if frames_b.dim() != 5:
        raise RuntimeError(f"Expected frames as [B,T,C,H,W], got {tuple(frames_b.shape)}")

    model_in_ch = max(1, int(model_in_ch))
    if frames_b.shape[2] == model_in_ch:
        return frames_b

    if frames_b.shape[2] + 1 == model_in_ch:
        b, t, _, h, w = frames_b.shape
        depth = _normalized_depth_map(b, h, w, frames_b.device, frames_b.dtype)
        depth_seq = depth.unsqueeze(1).expand(b, t, 1, h, w)
        return torch.cat([frames_b, depth_seq], dim=2)

    raise RuntimeError(
        f"Input channel mismatch: model expects {model_in_ch}, prepared {frames_b.shape[2]} channels."
    )


def extract_pred_and_aux(out: Any) -> Tuple[torch.Tensor, Dict[str, Any]]:
    aux: Dict[str, Any] = {}
    pred: Optional[torch.Tensor] = None

    if isinstance(out, (tuple, list)):
        if not out:
            raise RuntimeError("Model returned an empty tuple/list.")
        pred = out[0]
        if len(out) > 1 and isinstance(out[1], dict):
            aux = out[1]
    elif isinstance(out, dict):
        if "corrected" in out and torch.is_tensor(out["corrected"]):
            pred = out["corrected"]
        else:
            for value in out.values():
                if torch.is_tensor(value) and value.dim() >= 3:
                    pred = value
                    break
        aux = out
    elif torch.is_tensor(out):
        pred = out
    else:
        raise RuntimeError(f"Unsupported model output type: {type(out)}")

    if pred is None:
        raise RuntimeError("Could not find a prediction tensor in model output.")
    return pred, aux


def get_aux_map(
    aux: Dict[str, Any],
    key: str,
    target_hw: Optional[Tuple[int, int]] = None,
) -> Optional[torch.Tensor]:
    if not isinstance(aux, dict):
        return None

    value = aux.get(key)
    if not torch.is_tensor(value):
        return None

    tensor = _to_bchw_or_none(value)
    if tensor is None:
        return None
    if target_hw is not None and tensor.shape[-2:] != target_hw:
        tensor = F.interpolate(tensor, size=target_hw, mode="bilinear", align_corners=False)
    return tensor


def derive_gain_map(aux: Dict[str, Any], target_hw: Tuple[int, int]) -> Optional[torch.Tensor]:
    gain = get_aux_map(aux, "gain", target_hw)
    if gain is not None:
        return gain.clamp(min=0.0)

    illum = get_aux_map(aux, "illum", target_hw)
    lowrank = get_aux_map(aux, "lowrank", target_hw)
    if illum is None or lowrank is None:
        return None
    return (1.0 / (illum * lowrank + EPS)).clamp(min=0.0, max=20.0)


def _detect_sector_like(center: torch.Tensor) -> bool:
    """Heuristic detector for sector/fan probes based on dark top corners."""
    if center.ndim != 4:
        return False
    _, _, h, w = center.shape
    if h < 16 or w < 16:
        return False
    ph = max(4, h // 8)
    pw = max(4, w // 8)
    tl = center[:, :, :ph, :pw].mean()
    tr = center[:, :, :ph, -pw:].mean()
    mid_top = center[:, :, :ph, w // 2 - pw // 2 : w // 2 + pw // 2].mean()
    return bool((tl < 0.06) and (tr < 0.06) and (mid_top > 0.10))


def _warp_gain_to_sector(gain_map: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Map vertical-depth gain profile into radial-depth (sector) geometry."""
    b, _, h, w = gain_map.shape
    device = gain_map.device
    dtype = gain_map.dtype

    yy = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w)
    # Slightly above image to mimic probe apex.
    apex_y = torch.tensor(-0.10, device=device, dtype=dtype)
    rr = torch.sqrt(xx * xx + (yy - apex_y) * (yy - apex_y))
    rr = rr / (rr.max() + EPS)
    rr = rr.clamp(0.0, 1.0)
    rr = rr.expand(b, 1, h, w)

    profile = gain_map.mean(dim=3, keepdim=True)  # [B,1,H,1]
    grid_y = rr * 2.0 - 1.0
    grid_x = torch.zeros_like(grid_y)
    grid = torch.stack([grid_x.squeeze(1), grid_y.squeeze(1)], dim=-1)  # [B,H,W,2]
    sector_gain = F.grid_sample(profile, grid, mode="bilinear", padding_mode="border", align_corners=True)

    valid = (center > 0.02).to(dtype)
    return sector_gain * valid + gain_map * (1.0 - valid)


def _apply_gain_geometry(gain_map: torch.Tensor, center: torch.Tensor, gain_geometry: str) -> torch.Tensor:
    mode = (gain_geometry or "auto").strip().lower()
    if mode == "auto":
        mode = "sector" if _detect_sector_like(center) else "linear"
    if mode == "sector":
        return _warp_gain_to_sector(gain_map, center)
    # For model/none/raw/linear or unknown values, keep model-provided geometry untouched.
    return gain_map


def recompute_prediction(
    pred: torch.Tensor,
    aux: Dict[str, Any],
    center: torch.Tensor,
    *,
    gain_amp: float,
    gain_gamma: float,
    blend_to_gain: float,
    suppress_residual: bool,
    gain_geometry: str = "auto",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Rebuild output image from model aux maps using user-tunable gain controls."""
    pred_base = pred.clone()

    if suppress_residual:
        residual = get_aux_map(aux, "residual", pred.shape[-2:])
        if residual is not None:
            pred_base = (pred_base - residual).clamp(0.0, 1.0)

    gain_map = derive_gain_map(aux, pred.shape[-2:])
    if gain_map is None:
        return pred_base, None

    gain_map = _apply_gain_geometry(gain_map, center, gain_geometry)

    gain_mean = gain_map.mean(dim=(2, 3), keepdim=True)
    gain_rel = gain_map / (gain_mean + EPS)
    gain_rel = torch.pow(gain_rel.clamp(1e-4, 10.0), float(gain_gamma))
    gain_rel = 1.0 + (gain_rel - 1.0) * float(gain_amp)
    gain_adjusted = (gain_mean * gain_rel).clamp(min=0.05, max=20.0)

    gain_only = (center * gain_adjusted).clamp(0.0, 1.0)
    blend = float(np.clip(blend_to_gain, 0.0, 1.0))
    output = ((1.0 - blend) * pred_base + blend * gain_only).clamp(0.0, 1.0)
    return output, gain_adjusted


def looks_like_state_dict(candidate: Any) -> bool:
    if not isinstance(candidate, dict) or not candidate:
        return False
    tensor_values = sum(torch.is_tensor(value) for value in candidate.values())
    return tensor_values >= max(5, int(0.7 * len(candidate)))


def choose_state_dict(checkpoint: Dict[str, Any], prefer_ema: bool) -> Tuple[Dict[str, torch.Tensor], str]:
    """Pick the best available weight dictionary from heterogeneous checkpoint layouts."""
    ema_state = checkpoint.get("ema_G")
    if prefer_ema and looks_like_state_dict(ema_state):
        return ema_state, "ema_G"

    g_state = checkpoint.get("G")
    if looks_like_state_dict(g_state):
        return g_state, "G"

    state_dict = checkpoint.get("state_dict")
    if looks_like_state_dict(state_dict):
        return state_dict, "state_dict"

    if looks_like_state_dict(checkpoint):
        return checkpoint, "root"
    raise RuntimeError("Could not find a compatible state_dict in checkpoint.")


def _looks_like_stale_geogain_ema(checkpoint: Dict[str, Any]) -> bool:
    """
    Detect legacy EMA checkpoints where BatchNorm running stats were never synced.
    """
    ema_state = checkpoint.get("ema_G")
    g_state = checkpoint.get("G")
    if not (looks_like_state_dict(ema_state) and looks_like_state_dict(g_state)):
        return False

    checked = 0
    stale_hits = 0
    for key, ema_tensor in ema_state.items():
        if key not in g_state:
            continue
        g_tensor = g_state[key]
        if not (torch.is_tensor(ema_tensor) and torch.is_tensor(g_tensor)):
            continue
        if key.endswith("running_mean"):
            checked += 1
            ema_dev = float(ema_tensor.detach().abs().max().item())
            g_dev = float(g_tensor.detach().abs().max().item())
            if ema_dev <= 1e-7 and g_dev > 1e-3:
                stale_hits += 1
        elif key.endswith("running_var"):
            checked += 1
            ema_dev = float((ema_tensor.detach() - 1.0).abs().max().item())
            g_dev = float((g_tensor.detach() - 1.0).abs().max().item())
            if ema_dev <= 1e-7 and g_dev > 1e-3:
                stale_hits += 1

    if checked < 4:
        return False
    return (stale_hits / float(checked)) >= 0.75


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(key.startswith("module.") for key in state_dict.keys()):
        return state_dict
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def detect_model_kind(checkpoint: Dict[str, Any], state_dict: Dict[str, torch.Tensor]) -> str:
    marker = checkpoint.get("generator_type")
    if isinstance(marker, str):
        marker = marker.lower()
        if "geogain" in marker:
            return "geogain"
        if "physics" in marker:
            return "physics_gain"
        if "pix2pix" in marker:
            return "pix2pix"

    keys = set(state_dict.keys())
    if any(key.startswith("global_head.") for key in keys) and any(key.startswith("profile_head.") for key in keys):
        return "geogain"
    if any(key.startswith("enc1.") for key in keys):
        return "physics_gain"
    if any(key.startswith("inc.") for key in keys) and any(key.startswith("up1.") for key in keys):
        return "pix2pix"
    return "default"


def infer_predict_gain(checkpoint: Dict[str, Any], state_dict: Dict[str, torch.Tensor]) -> bool:
    marker = checkpoint.get("generator_type")
    if isinstance(marker, bool):
        return marker
    if any("head_gain" in key for key in state_dict.keys()):
        return True
    return False


def _geogain_channels_from_total(total_channels: int, win_hint: int) -> int:
    """Convert flattened GeoGain input channels back to channels-per-frame."""
    win = max(1, int(win_hint))
    return max(1, int(round(float(total_channels) / float(win))))


def infer_input_channels(
    state_dict: Dict[str, torch.Tensor],
    model_kind: str,
    *,
    win_hint: int = 5,
) -> int:
    """Infer model input channels directly from first-layer weights."""
    key_candidates = {
        "geogain": ["stem.block.0.weight"],
        "physics_gain": ["enc1.weight"],
        "pix2pix": ["inc.net.0.weight", "inc.net.1.weight"],
        "default": ["enc.e1.c.0.weight", "enc.e1.c.1.weight"],
    }
    ordered_keys = key_candidates.get(model_kind, []) + [
        "enc.e1.c.0.weight",
        "enc1.weight",
        "inc.net.0.weight",
    ]
    is_geogain = (model_kind == "geogain")
    for key in ordered_keys:
        value = state_dict.get(key)
        if torch.is_tensor(value) and value.ndim >= 2:
            in_ch = int(value.shape[1])
            return _geogain_channels_from_total(in_ch, win_hint) if is_geogain else in_ch
    for value in state_dict.values():
        if torch.is_tensor(value) and value.ndim == 4:
            in_ch = int(value.shape[1])
            return _geogain_channels_from_total(in_ch, win_hint) if is_geogain else in_ch
    return 1


def _load_training_config_near_checkpoint(checkpoint_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    ckpt = Path(checkpoint_path).resolve()
    candidates = [
        ckpt.parent.parent / "config_used.yaml",  # runs/<exp>/checkpoints/ckpt.pt -> runs/<exp>/config_used.yaml
        ckpt.parent / "config_used.yaml",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            with open(candidate, "r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle)
            if isinstance(loaded, dict):
                return loaded, str(candidate)
        except Exception:
            continue
    return None, None


def _resolve_tgc_geometry(cfg: Dict[str, Any]) -> str:
    mode = str(cfg.get("train", {}).get("tgc_geometry", "linear")).strip().lower()
    return "curved" if mode == "curved" else "linear"


def _resolve_gain_tgc_bias(cfg: Dict[str, Any]) -> float:
    train_cfg = cfg.get("train", {})
    geometry_mode = _resolve_tgc_geometry(cfg)
    if geometry_mode == "curved":
        if "gain_tgc_bias_curved" in train_cfg:
            return float(train_cfg.get("gain_tgc_bias_curved", 0.0))
        legacy = float(train_cfg.get("gain_tgc_bias", 0.0))
        if legacy > 0.5:
            return 0.0
        return legacy
    if "gain_tgc_bias_linear" in train_cfg:
        return float(train_cfg.get("gain_tgc_bias_linear", 0.995))
    return float(train_cfg.get("gain_tgc_bias", 0.995))


def _filter_init_kwargs(cls: type, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    valid = set(inspect.signature(cls.__init__).parameters.keys())
    valid.discard("self")
    return {key: value for key, value in kwargs.items() if key in valid}


def _generator_init_kwargs_from_cfg(
    cfg: Optional[Dict[str, Any]],
    *,
    in_ch: int,
    predict_gain: bool,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"in_ch": in_ch, "predict_gain": bool(predict_gain)}
    if not isinstance(cfg, dict):
        return kwargs

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    kwargs.update(
        {
            "base": int(model_cfg.get("base_ch", 64)),
            "win": int(model_cfg.get("win", 5)),
            "heads": int(model_cfg.get("heads", 4)),
            "dim_attn": int(model_cfg.get("dim_attn", 64)),
            "use_skips": bool(model_cfg.get("use_skips", True)),
            "residual_scale": float(train_cfg.get("residual_scale", 0.12)),
            "predict_gain": bool(train_cfg.get("predict_gain", predict_gain)),
            "gain_min": float(train_cfg.get("gain_min", 0.6)),
            "gain_max": float(train_cfg.get("gain_max", 1.6)),
            "blend_policy": float(train_cfg.get("blend_policy", 0.15)),
            "enforce_vertical_illum": bool(model_cfg.get("enforce_vertical_illum", False)),
            "hf_preserve": float(train_cfg.get("hf_preserve", 0.25)),
            "residual_clip": float(train_cfg.get("residual_clip", 0.10)),
            "strict_gain_path": bool(train_cfg.get("strict_gain_path", True)),
            "gain_tgc_bias": float(_resolve_gain_tgc_bias(cfg)),
            "gain_profile_smooth_kernel": int(train_cfg.get("gain_profile_smooth_kernel", 25)),
            "gain_map_smooth_kernel": int(train_cfg.get("gain_map_smooth_kernel", 7)),
        }
    )
    return kwargs


def _geogain_init_kwargs_from_cfg(
    cfg: Optional[Dict[str, Any]],
    *,
    in_ch: int,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"in_ch": int(max(1, in_ch))}
    if not isinstance(cfg, dict):
        return kwargs

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    kwargs.update(
        {
            "win": int(model_cfg.get("win", 5)),
            "base_ch": int(model_cfg.get("base_ch", 24)),
            "width_mult": float(model_cfg.get("width_mult", 1.0)),
            "gain_min": float(train_cfg.get("gain_min", 0.6)),
            "gain_max": float(train_cfg.get("gain_max", 1.6)),
            "tgc_geometry": str(train_cfg.get("tgc_geometry", "linear")),
            "strict_gain_path": bool(train_cfg.get("strict_gain_path", True)),
            "profile_bins": int(train_cfg.get("gain_profile_bins", 8)),
            "residual_downsample": int(train_cfg.get("gain_residual_downsample", 8)),
            "log_gain_min": float(train_cfg.get("gain_log_min", -0.6)),
            "log_gain_max": float(train_cfg.get("gain_log_max", 0.6)),
            "residual_log_gain_max": float(train_cfg.get("gain_residual_log_max", 0.20)),
            "non_strict_refine": bool(train_cfg.get("gain_non_strict_refine", False)),
            "refine_scale": float(train_cfg.get("gain_refine_scale", 0.02)),
            "curved_mask_quantile": float(train_cfg.get("curved_mask_quantile", 0.08)),
            "curved_mask_smooth_kernel": int(train_cfg.get("curved_mask_smooth_kernel", 7)),
            "curved_mask_min_threshold": float(train_cfg.get("curved_mask_min_threshold", 1.0 / 255.0)),
            "curved_mask_dilate_kernel": int(train_cfg.get("curved_mask_dilate_kernel", 5)),
            "curved_mask_erode_kernel": int(train_cfg.get("curved_mask_erode_kernel", 3)),
        }
    )
    return kwargs


def _resolve_gain_bounds(cfg: Optional[Dict[str, Any]]) -> Tuple[float, float]:
    if not isinstance(cfg, dict):
        return 0.6, 1.6
    train_cfg = cfg.get("train", {})
    gmin = float(train_cfg.get("gain_min", 0.6))
    gmax = float(train_cfg.get("gain_max", 1.6))
    if gmin > gmax:
        gmin, gmax = gmax, gmin
    return gmin, gmax


def _normalize_tgc_geometry(mode: Any) -> str:
    value = str(mode).strip().lower()
    return "curved" if value == "curved" else "linear"


def _extract_geogain_hparams(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    hparams = checkpoint.get("geogain_hparams")
    if isinstance(hparams, dict):
        return dict(hparams)
    return {}


def _infer_geogain_tgc_geometry(checkpoint_path: str, checkpoint: Dict[str, Any], default: str = "linear") -> str:
    hparams = _extract_geogain_hparams(checkpoint)
    candidates = [
        hparams.get("tgc_geometry"),
        checkpoint.get("tgc_geometry"),
        checkpoint.get("geogain_tgc_geometry"),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        return _normalize_tgc_geometry(candidate)

    path_hint = str(checkpoint_path).lower()
    if any(token in path_hint for token in ("curved", "echonet", "sector", "fan")):
        return "curved"
    if any(token in path_hint for token in ("linear", "linearscan")):
        return "linear"
    return _normalize_tgc_geometry(default)


def _infer_win_hint(cfg_used: Optional[Dict[str, Any]], checkpoint: Dict[str, Any], default: int = 5) -> int:
    if isinstance(cfg_used, dict):
        model_cfg = cfg_used.get("model", {})
        data_cfg = cfg_used.get("data", {})
        val = model_cfg.get("win", data_cfg.get("win", default))
        try:
            return max(1, int(val))
        except Exception:
            return int(default)

    hparams = _extract_geogain_hparams(checkpoint)
    for key in ("win", "model_win"):
        if key in hparams:
            try:
                return max(1, int(hparams[key]))
            except Exception:
                pass
        if key in checkpoint:
            try:
                return max(1, int(checkpoint[key]))
            except Exception:
                pass
    return int(default)


def _apply_geogain_checkpoint_hparams(
    kwargs: Dict[str, Any],
    checkpoint: Dict[str, Any],
    checkpoint_path: str,
    cfg_used: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    out = dict(kwargs)
    hparams = _extract_geogain_hparams(checkpoint)
    for key in (
        "in_ch",
        "win",
        "gain_min",
        "gain_max",
        "strict_gain_path",
        "profile_bins",
        "residual_downsample",
        "log_gain_min",
        "log_gain_max",
        "residual_log_gain_max",
        "non_strict_refine",
        "refine_scale",
        "curved_mask_quantile",
        "curved_mask_smooth_kernel",
        "curved_mask_min_threshold",
        "curved_mask_dilate_kernel",
        "curved_mask_erode_kernel",
    ):
        if key in hparams:
            out[key] = hparams[key]

    if "tgc_geometry" in hparams:
        out["tgc_geometry"] = _normalize_tgc_geometry(hparams["tgc_geometry"])
    elif not isinstance(cfg_used, dict):
        out["tgc_geometry"] = _infer_geogain_tgc_geometry(checkpoint_path, checkpoint)

    return out


def _infer_geogain_base_ch(state_dict: Dict[str, torch.Tensor], default: int = 24) -> int:
    stem_w = state_dict.get("stem.block.0.weight")
    if torch.is_tensor(stem_w) and stem_w.ndim == 4:
        return int(max(8, int(stem_w.shape[0])))
    stem_bn = state_dict.get("stem.block.1.weight")
    if torch.is_tensor(stem_bn) and stem_bn.ndim == 1:
        return int(max(8, int(stem_bn.shape[0])))
    return int(max(8, int(default)))


def load_model_from_checkpoint(
    checkpoint_path: str,
    *,
    prefer_ema: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load a checkpoint and rebuild the correct generator variant with robust fallbacks."""
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unsupported checkpoint format. Expected dictionary checkpoint.")

    state_dict, source = choose_state_dict(checkpoint, prefer_ema)
    state_dict = strip_module_prefix(state_dict)
    model_kind = detect_model_kind(checkpoint, state_dict)
    if source == "ema_G" and model_kind == "geogain" and _looks_like_stale_geogain_ema(checkpoint):
        g_state = checkpoint.get("G")
        if looks_like_state_dict(g_state):
            state_dict = strip_module_prefix(g_state)
            source = "G_fallback_from_stale_ema"
            model_kind = detect_model_kind(checkpoint, state_dict)
    cfg_used, cfg_path = _load_training_config_near_checkpoint(checkpoint_path)
    win_hint = _infer_win_hint(cfg_used, checkpoint, default=5)
    in_ch = max(1, infer_input_channels(state_dict, model_kind, win_hint=win_hint))
    gain_min, gain_max = _resolve_gain_bounds(cfg_used)

    if model_kind == "geogain":
        # GeoGain checkpoints can carry architecture hparams; prefer those over sidecar config.
        geogain_kwargs = _geogain_init_kwargs_from_cfg(cfg_used, in_ch=in_ch)
        geogain_kwargs = _apply_geogain_checkpoint_hparams(
            geogain_kwargs,
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            cfg_used=cfg_used,
        )
        # Reconstruct GeoGain architecture from checkpoint-effective stem width.
        # This avoids config-sidecar drift (e.g., stale width_mult) causing shape mismatches.
        geogain_kwargs["base_ch"] = _infer_geogain_base_ch(
            state_dict,
            default=int(geogain_kwargs.get("base_ch", 24)),
        )
        geogain_kwargs["width_mult"] = 1.0
        model: torch.nn.Module = GeoGainNet(
            **_filter_init_kwargs(
                GeoGainNet,
                geogain_kwargs,
            )
        )
    elif model_kind == "physics_gain":
        model: torch.nn.Module = PhysicsGainGenerator(in_ch=in_ch, base=32)
    elif model_kind == "pix2pix":
        if UNetGenerator is None:
            raise RuntimeError("Checkpoint appears to be pix2pix, but models/pix2pix.py is unavailable.")
        pix_cfg = cfg_used.get("pix2pix", {}) if isinstance(cfg_used, dict) else {}
        model = UNetGenerator(
            **_filter_init_kwargs(
                UNetGenerator,
                {
                    "in_ch": in_ch,
                    "out_ch": 1,
                    "ngf": int(pix_cfg.get("ngf", 64)),
                    "bilinear": bool(pix_cfg.get("bilinear", True)),
                    "predict_residual": bool(pix_cfg.get("predict_residual", True)),
                    "residual_scale": float(pix_cfg.get("residual_scale", 0.2)),
                },
            )
        )
    else:
        model = Generator(
            **_filter_init_kwargs(
                Generator,
                _generator_init_kwargs_from_cfg(
                    cfg_used,
                    in_ch=in_ch,
                    predict_gain=infer_predict_gain(checkpoint, state_dict),
                ),
            )
        )

    incompatible = model.load_state_dict(state_dict, strict=False)
    model.to(target_device)
    model.eval()

    if model_kind == "geogain":
        gain_min = float(getattr(model, "gain_min", gain_min))
        gain_max = float(getattr(model, "gain_max", gain_max))
        tgc_geometry = str(getattr(model, "tgc_geometry", "unknown"))
    else:
        tgc_geometry = _resolve_tgc_geometry(cfg_used) if isinstance(cfg_used, dict) else "unknown"

    meta = {
        "model_kind": model_kind,
        "state_source": source,
        "params": sum(p.numel() for p in model.parameters()),
        "epoch": checkpoint.get("epoch"),
        "in_ch": in_ch,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "device": str(target_device),
        "config_path": cfg_path,
        "tgc_geometry": tgc_geometry,
        "gain_tgc_bias": _resolve_gain_tgc_bias(cfg_used) if isinstance(cfg_used, dict) else None,
        "gain_min": gain_min,
        "gain_max": gain_max,
    }
    return model, meta


def decode_video_to_gray_frames(path: str) -> Tuple[List[np.ndarray], float]:
    """Decode a video into uint8 grayscale frames and return the source FPS."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    fps = _sanitize_fps(float(cap.get(cv2.CAP_PROP_FPS)))
    frames: List[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError("Video decode failed or produced zero frames.")
    return frames, fps


def _build_window_indices(frame_count: int, win: int) -> np.ndarray:
    if frame_count <= 0:
        raise ValueError("frame_count must be > 0")
    win = int(win)
    if win < 1:
        raise ValueError("win must be >= 1")
    if win % 2 == 0:
        raise ValueError("win must be odd")
    half = win // 2
    base = np.arange(frame_count, dtype=np.int64)[:, None]
    offsets = np.arange(-half, half + 1, dtype=np.int64)[None, :]
    return np.clip(base + offsets, 0, frame_count - 1)


def _compute_motion_mean_abs_diff(input_frames: np.ndarray) -> np.ndarray:
    n = int(input_frames.shape[0])
    motion = np.zeros((n,), dtype=np.float32)
    if n < 2:
        return motion
    for idx in range(1, n):
        motion[idx] = float(np.mean(np.abs(input_frames[idx] - input_frames[idx - 1])))
    motion[0] = motion[1]
    return motion


def _alpha_from_motion(motion: np.ndarray, opts: StabilizationOptions) -> np.ndarray:
    alpha = float(opts.alpha_base) + float(opts.motion_sensitivity) * motion.astype(np.float32)
    return np.clip(alpha, float(opts.alpha_min), float(opts.alpha_max)).astype(np.float32)


def _ema_two_pass_log_gain(
    gain_seq: np.ndarray,
    alpha_seq: np.ndarray,
    *,
    gain_min: float,
    gain_max: float,
) -> np.ndarray:
    if gain_seq.ndim != 3:
        raise ValueError(f"Expected gain_seq [N,H,W], got {gain_seq.shape}")
    n = int(gain_seq.shape[0])
    if n == 0:
        return gain_seq.copy()

    gain_clip = np.clip(gain_seq.astype(np.float32, copy=False), gain_min, gain_max)
    log_gain = np.log(np.clip(gain_clip, EPS, None))
    alpha = np.clip(alpha_seq.astype(np.float32, copy=False), 0.0, 1.0).reshape(n, 1, 1)

    # Forward + backward EMA reduces lag compared to one-direction filtering.
    fw = np.empty_like(log_gain)
    bw = np.empty_like(log_gain)
    fw[0] = log_gain[0]
    for idx in range(1, n):
        a = alpha[idx]
        fw[idx] = a * log_gain[idx] + (1.0 - a) * fw[idx - 1]

    bw[n - 1] = log_gain[n - 1]
    for idx in range(n - 2, -1, -1):
        a = alpha[idx]
        bw[idx] = a * log_gain[idx] + (1.0 - a) * bw[idx + 1]

    stable_log = 0.5 * (fw + bw)
    return np.clip(np.exp(stable_log), gain_min, gain_max).astype(np.float32, copy=False)


def _depth_profile(frame: np.ndarray, kernel: int = 9) -> np.ndarray:
    prof = frame.mean(axis=1).astype(np.float32)
    k = max(1, int(kernel))
    if k % 2 == 0:
        k += 1
    if k > 1:
        prof_t = torch.from_numpy(prof).view(1, 1, -1)
        prof_t = F.avg_pool1d(prof_t, kernel_size=k, stride=1, padding=k // 2)
        prof = prof_t.view(-1).numpy().astype(np.float32)
    return prof


def compute_temporal_metrics(frames: np.ndarray, *, profile_kernel: int = 9) -> Dict[str, float]:
    if frames.ndim != 3:
        raise ValueError(f"Expected frames [N,H,W], got {frames.shape}")
    n = int(frames.shape[0])
    if n < 2:
        return {
            "temporal_mad_mean": float("nan"),
            "temporal_mad_std": float("nan"),
            "temporal_profile_l1_mean": float("nan"),
            "temporal_profile_l1_std": float("nan"),
        }

    mad_vals: List[float] = []
    prof_vals: List[float] = []
    prev = frames[0]
    prev_prof = _depth_profile(prev, kernel=profile_kernel)
    for idx in range(1, n):
        cur = frames[idx]
        mad_vals.append(float(np.mean(np.abs(cur - prev))))
        cur_prof = _depth_profile(cur, kernel=profile_kernel)
        prof_vals.append(float(np.mean(np.abs(cur_prof - prev_prof))))
        prev = cur
        prev_prof = cur_prof

    return {
        "temporal_mad_mean": float(np.mean(mad_vals)),
        "temporal_mad_std": float(np.std(mad_vals)),
        "temporal_profile_l1_mean": float(np.mean(prof_vals)),
        "temporal_profile_l1_std": float(np.std(prof_vals)),
    }


def _tensor_channel0_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Detach and export [B,1,H,W] tensor to [B,H,W] float32 NumPy."""
    return tensor[:, 0].detach().cpu().numpy().astype(np.float32, copy=False)


def _notify_progress_or_cancel(
    progress_callback: Optional[Callable[[int, int, str], bool]],
    *,
    current: int,
    total: int,
    stage: str,
) -> None:
    if progress_callback is None:
        return
    keep_going = progress_callback(current, total, stage)
    if keep_going is False:
        raise RuntimeError("Video processing canceled.")


@torch.inference_mode()
def infer_video_frames(
    *,
    model: torch.nn.Module,
    frames: Sequence[np.ndarray],
    model_in_ch: int,
    postprocess: Optional[PostprocessOptions] = None,
    batch_size: int = 8,
    win: int = 5,
    device: Optional[torch.device] = None,
    progress_callback: Optional[Callable[[int, int, str], bool]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run center-frame prediction for all frame indices using edge-padded windows.

    Returns:
      input_f: [N,H,W] float32
      pred_raw: [N,H,W] float32
      pred_final: [N,H,W] float32
      gain_raw: [N,H,W] float32 (explicit gain when available, else pseudo gain)
    """
    if not frames:
        raise RuntimeError("No frames provided.")
    opts = postprocess or PostprocessOptions()
    target_device = device or next(model.parameters()).device
    bs = max(1, int(batch_size))

    input_f = np.stack([_to_float01_gray(f) for f in frames], axis=0).astype(np.float32, copy=False)
    n, h, w = input_f.shape
    frame_tensor = torch.from_numpy(input_f).unsqueeze(1)  # [N,1,H,W]
    win_idx = _build_window_indices(n, win=win)

    pred_raw = np.empty((n, h, w), dtype=np.float32)
    pred_final = np.empty((n, h, w), dtype=np.float32)
    gain_raw = np.empty((n, h, w), dtype=np.float32)

    for start in range(0, n, bs):
        end = min(n, start + bs)
        idx = torch.from_numpy(win_idx[start:end]).long()  # [B,T]
        # Edge-padded temporal window around each center frame.
        windows = frame_tensor[idx]  # [B,T,1,H,W]
        centers = windows[:, windows.shape[1] // 2, :1].to(target_device)
        model_input = _prepare_model_input(windows.to(target_device), model_in_ch=model_in_ch)

        out = model(model_input)
        pred, aux = extract_pred_and_aux(out)
        pred = ensure_bchw(pred).clamp(0.0, 1.0)
        final_pred, gain_adj = recompute_prediction(
            pred=pred,
            aux=aux,
            center=centers,
            gain_amp=float(opts.gain_amp),
            gain_gamma=float(opts.gain_gamma),
            blend_to_gain=float(opts.blend_to_gain),
            suppress_residual=bool(opts.suppress_residual),
            gain_geometry=str(opts.gain_geometry),
        )

        pred_np = _tensor_channel0_to_numpy(pred)
        final_np = _tensor_channel0_to_numpy(final_pred)
        center_np = _tensor_channel0_to_numpy(centers)
        if gain_adj is not None:
            gain_np = _tensor_channel0_to_numpy(gain_adj)
        else:
            # Backward-compatible pseudo gain when model does not expose explicit gain maps.
            gain_np = np.clip(final_np / np.clip(center_np, EPS, None), 0.05, 20.0).astype(np.float32, copy=False)

        pred_raw[start:end] = pred_np
        pred_final[start:end] = final_np
        gain_raw[start:end] = gain_np

        _notify_progress_or_cancel(progress_callback, current=end, total=n, stage="Running model inference")

    return input_f, pred_raw, pred_final, gain_raw


def stabilize_video_predictions(
    input_frames: np.ndarray,
    pred_frames: np.ndarray,
    gain_raw: np.ndarray,
    *,
    options: Optional[StabilizationOptions] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply adaptive two-pass EMA smoothing in log-gain space and rebuild predictions."""
    opts = options or StabilizationOptions()
    if input_frames.shape != pred_frames.shape or input_frames.shape != gain_raw.shape:
        raise ValueError("input_frames, pred_frames, and gain_raw must share shape [N,H,W].")

    n = int(input_frames.shape[0])
    motion = _compute_motion_mean_abs_diff(input_frames)
    alpha = _alpha_from_motion(motion, opts)
    if n == 0 or not opts.enabled:
        return pred_frames.copy(), gain_raw.copy(), motion, alpha

    g_min = min(float(opts.gain_min), float(opts.gain_max))
    g_max = max(float(opts.gain_min), float(opts.gain_max))
    gain_stable = _ema_two_pass_log_gain(gain_raw, alpha, gain_min=g_min, gain_max=g_max)
    pred_stable = np.clip(input_frames * gain_stable, 0.0, 1.0).astype(np.float32, copy=False)
    return pred_stable, gain_stable, motion, alpha


def process_full_video(
    *,
    model: torch.nn.Module,
    frames: Sequence[np.ndarray],
    model_in_ch: int,
    postprocess: Optional[PostprocessOptions] = None,
    stabilization: Optional[StabilizationOptions] = None,
    batch_size: int = 8,
    win: int = 5,
    device: Optional[torch.device] = None,
    progress_callback: Optional[Callable[[int, int, str], bool]] = None,
) -> VideoInferenceOutput:
    """Run inference, temporal stabilization, and summary metrics for one full clip."""
    input_f, pred_raw, pred_final, gain_raw = infer_video_frames(
        model=model,
        frames=frames,
        model_in_ch=model_in_ch,
        postprocess=postprocess,
        batch_size=batch_size,
        win=win,
        device=device,
        progress_callback=progress_callback,
    )
    _notify_progress_or_cancel(
        progress_callback,
        current=len(input_f),
        total=len(input_f),
        stage="Stabilizing gain sequence",
    )

    pred_stable, gain_stable, motion, alpha = stabilize_video_predictions(
        input_frames=input_f,
        pred_frames=pred_final,
        gain_raw=gain_raw,
        options=stabilization,
    )
    profile_kernel = (stabilization.profile_kernel if stabilization is not None else 9)
    before = compute_temporal_metrics(pred_final, profile_kernel=profile_kernel)
    after = compute_temporal_metrics(pred_stable, profile_kernel=profile_kernel)
    improvement = {}
    for key in ("temporal_mad_mean", "temporal_profile_l1_mean"):
        b = before.get(key, float("nan"))
        a = after.get(key, float("nan"))
        if np.isfinite(b) and np.isfinite(a):
            improvement[f"{key}_delta"] = float(b - a)
            improvement[f"{key}_relative"] = float((b - a) / (b + EPS))

    return VideoInferenceOutput(
        input_frames=input_f,
        prediction_raw=pred_raw,
        prediction_final=pred_final,
        prediction_stabilized=pred_stable,
        gain_raw=gain_raw,
        gain_stabilized=gain_stable,
        motion_mean_abs_diff=motion.astype(np.float32, copy=False),
        alpha_per_frame=alpha.astype(np.float32, copy=False),
        temporal_before=before,
        temporal_after=after,
        temporal_improvement=improvement,
    )


def _float01_to_u8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def _writer_codecs(preferred_codec: str) -> List[str]:
    pref = (preferred_codec or "mp4v").strip()[:4]
    candidates: List[str] = []
    for code in (pref, "mp4v", "avc1", "XVID", "MJPG"):
        if len(code) == 4 and code not in candidates:
            candidates.append(code)
    return candidates


def write_gray_video(
    output_path: str,
    frames_float01: np.ndarray,
    *,
    fps: float,
    codec: str = "mp4v",
) -> str:
    arr = np.asarray(frames_float01)
    if arr.ndim != 3:
        raise ValueError(f"Expected frames [N,H,W], got {arr.shape}")
    if arr.shape[0] <= 0:
        raise ValueError("No frames to write.")

    n, h, w = arr.shape
    out_path = str(output_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fps_v = _sanitize_fps(float(fps))

    writer = None
    used_codec = None
    # Try preferred codec first, then fall back to broadly available alternatives.
    for code in _writer_codecs(codec):
        candidate = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*code), fps_v, (w, h), True)
        if candidate.isOpened():
            writer = candidate
            used_codec = code
            break
        candidate.release()

    if writer is None:
        raise RuntimeError(f"Failed to open video writer for: {out_path}")

    try:
        for idx in range(n):
            gray_u8 = _float01_to_u8(arr[idx])
            bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()
    return used_codec


def save_video_summary_json(
    json_path: str,
    *,
    input_video: str,
    output_video: str,
    frame_count: int,
    fps: float,
    model_meta: Dict[str, Any],
    postprocess: PostprocessOptions,
    stabilization: StabilizationOptions,
    output: VideoInferenceOutput,
    codec_used: str,
) -> None:
    payload = {
        "input_video": input_video,
        "output_video": output_video,
        "frame_count": int(frame_count),
        "fps": float(fps),
        "codec_used": str(codec_used),
        "model_meta": model_meta,
        "postprocess": {
            "gain_amp": float(postprocess.gain_amp),
            "gain_gamma": float(postprocess.gain_gamma),
            "blend_to_gain": float(postprocess.blend_to_gain),
            "suppress_residual": bool(postprocess.suppress_residual),
        },
        "stabilization": {
            "enabled": bool(stabilization.enabled),
            "alpha_min": float(stabilization.alpha_min),
            "alpha_max": float(stabilization.alpha_max),
            "alpha_base": float(stabilization.alpha_base),
            "motion_sensitivity": float(stabilization.motion_sensitivity),
            "gain_min": float(stabilization.gain_min),
            "gain_max": float(stabilization.gain_max),
            "profile_kernel": int(stabilization.profile_kernel),
        },
        "temporal_before": output.temporal_before,
        "temporal_after": output.temporal_after,
        "temporal_improvement": output.temporal_improvement,
    }
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
