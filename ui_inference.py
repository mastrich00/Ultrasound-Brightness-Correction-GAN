import sys
import time
import inspect
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PySide6 import QtCore, QtGui, QtWidgets

# Make local packages importable in both source and frozen (PyInstaller) modes.
_import_roots: List[Path] = [Path(__file__).resolve().parent]
if hasattr(sys, "_MEIPASS"):
    _import_roots.insert(0, Path(getattr(sys, "_MEIPASS")))
for _root in _import_roots:
    _root_s = str(_root)
    if _root_s not in sys.path:
        sys.path.insert(0, _root_s)

from models.generator import Generator, PhysicsGainGenerator  # noqa: E402
from models.geogain import GeoGainNet  # noqa: E402
from utils.ops import to_float01  # noqa: E402
from video_pipeline import (  # noqa: E402
    PostprocessOptions as VideoPostprocessOptions,
    StabilizationOptions as VideoStabilizationOptions,
    VideoInferenceOutput,
    decode_video_to_gray_frames as decode_video_to_gray_frames_with_fps,
    process_full_video,
    write_gray_video,
)

try:
    from models.pix2pix import UNetGenerator
except Exception:
    UNetGenerator = None


WINDOW_SIZE = 5
EPS = 1e-6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
APP_NAME = "Ultrasound Gain Correction"
APP_VERSION = "1.0.0"
GAIN_AUTO_VIS_SPAN_THRESHOLD = 0.20


def _normalize_odd_window_size(value: Any, *, minimum: int = 1, fallback: Optional[int] = None) -> int:
    """Return a positive odd window length while preserving caller intent."""
    fallback_val = int(minimum if fallback is None else fallback)
    win = int(value)
    if win < int(minimum):
        win = fallback_val
    if win % 2 == 0:
        win += 1
    return win


def _percentile_span(arr: np.ndarray, *, q_low: float = 5.0, q_high: float = 95.0) -> float:
    arr_f = np.asarray(arr, dtype=np.float32)
    return float(np.percentile(arr_f, q_high) - np.percentile(arr_f, q_low))


def _resource_base() -> Path:
    if hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent


def find_app_icon() -> Optional[Path]:
    base = _resource_base()
    candidates = [
        base / "packaging" / "windows" / "app_icon.png",
        Path(__file__).resolve().parent / "packaging" / "windows" / "app_icon.png",
        Path(__file__).resolve().parent / "preview_first.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def ensure_bchw(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4:
        return x
    if x.dim() == 3:
        return x.unsqueeze(1)
    if x.dim() == 2:
        return x.unsqueeze(0).unsqueeze(0)
    if x.dim() == 5 and x.shape[1] == 1:
        return x[:, 0]
    raise RuntimeError(f"Unexpected tensor shape: {tuple(x.shape)}")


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


def looks_like_state_dict(candidate: Any) -> bool:
    if not isinstance(candidate, dict) or not candidate:
        return False
    tensor_values = sum(torch.is_tensor(value) for value in candidate.values())
    return tensor_values >= max(5, int(0.7 * len(candidate)))


def choose_state_dict(checkpoint: Dict[str, Any], prefer_ema: bool) -> Tuple[Dict[str, torch.Tensor], str]:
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


def infer_input_channels(
    state_dict: Dict[str, torch.Tensor],
    model_kind: str,
    *,
    win_hint: int = 5,
) -> int:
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
    for key in ordered_keys:
        value = state_dict.get(key)
        if torch.is_tensor(value) and value.ndim >= 2:
            if model_kind == "geogain":
                in_all = int(value.shape[1])
                win = max(1, int(win_hint))
                return max(1, int(round(float(in_all) / float(win))))
            return int(value.shape[1])
    for value in state_dict.values():
        if torch.is_tensor(value) and value.ndim == 4:
            if model_kind == "geogain":
                in_all = int(value.shape[1])
                win = max(1, int(win_hint))
                return max(1, int(round(float(in_all) / float(win))))
            return int(value.shape[1])
    return 1


def _load_training_config_near_checkpoint(checkpoint_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    ckpt = Path(checkpoint_path).resolve()
    candidates = [
        ckpt.parent.parent / "config_used.yaml",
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


def _infer_geogain_tgc_geometry(path: str, checkpoint: Dict[str, Any], default: str = "linear") -> str:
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

    path_hint = str(path).lower()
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
    path: str,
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
        out["tgc_geometry"] = _infer_geogain_tgc_geometry(path, checkpoint)

    return out


def _infer_geogain_base_ch(state_dict: Dict[str, torch.Tensor], default: int = 24) -> int:
    stem_w = state_dict.get("stem.block.0.weight")
    if torch.is_tensor(stem_w) and stem_w.ndim == 4:
        return int(max(8, int(stem_w.shape[0])))
    stem_bn = state_dict.get("stem.block.1.weight")
    if torch.is_tensor(stem_bn) and stem_bn.ndim == 1:
        return int(max(8, int(stem_bn.shape[0])))
    return int(max(8, int(default)))


def load_model_from_checkpoint(path: str, prefer_ema: bool) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load a checkpoint and reconstruct the correct generator variant for inference."""
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unsupported checkpoint format. Expected a dictionary checkpoint.")

    # Resolve the tensor source first, then infer model family from key signatures.
    state_dict, source = choose_state_dict(checkpoint, prefer_ema)
    state_dict = strip_module_prefix(state_dict)
    model_kind = detect_model_kind(checkpoint, state_dict)
    # Some historical GeoGain EMA exports left BatchNorm stats stale; auto-fallback to G when detected.
    if source == "ema_G" and model_kind == "geogain" and _looks_like_stale_geogain_ema(checkpoint):
        g_state = checkpoint.get("G")
        if looks_like_state_dict(g_state):
            state_dict = strip_module_prefix(g_state)
            source = "G_fallback_from_stale_ema"
            model_kind = detect_model_kind(checkpoint, state_dict)
    cfg_used, cfg_path = _load_training_config_near_checkpoint(path)
    win_hint = _infer_win_hint(cfg_used, checkpoint, default=5)
    in_ch = max(1, infer_input_channels(state_dict, model_kind, win_hint=win_hint))
    gain_min, gain_max = _resolve_gain_bounds(cfg_used)

    if model_kind == "geogain":
        geogain_kwargs = _geogain_init_kwargs_from_cfg(cfg_used, in_ch=in_ch)
        geogain_kwargs = _apply_geogain_checkpoint_hparams(
            geogain_kwargs,
            checkpoint=checkpoint,
            path=path,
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
    model.to(DEVICE)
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
        "config_path": cfg_path,
        "tgc_geometry": tgc_geometry,
        "gain_tgc_bias": _resolve_gain_tgc_bias(cfg_used) if isinstance(cfg_used, dict) else None,
        "gain_min": gain_min,
        "gain_max": gain_max,
    }
    return model, meta


def decode_video_to_gray_frames(path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        raise RuntimeError("Video decode failed or produced zero frames.")
    return frames


def stack_frame_paths(paths: Sequence[str]) -> Tuple[torch.Tensor, List[str], bool]:
    ordered_paths = sorted(paths, key=lambda p: Path(p).name.lower())
    names = [Path(p).name for p in ordered_paths]
    target_hw: Optional[Tuple[int, int]] = None
    resized_any = False
    tensors: List[torch.Tensor] = []

    for path in ordered_paths:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"Could not decode image: {path}")

        if target_hw is None:
            target_hw = gray.shape
        elif gray.shape != target_hw:
            resized_any = True
            gray = cv2.resize(gray, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)

        tensors.append(to_float01(torch.from_numpy(gray).unsqueeze(0)))

    return torch.stack(tensors, dim=0), names, resized_any


def try_stack_paired_train_style_from_bad_paths(
    paths: Sequence[str],
) -> Optional[Tuple[torch.Tensor, List[str], bool]]:
    """
    Build a training-style window from selected bad-frame paths when paired data exists:
      - neighbors from matching good/ paths
      - center from selected bad/ path
    Returns None if paths do not look like paired bad-frame inputs.
    """
    ordered_bad = sorted(paths, key=lambda p: Path(p).name.lower())
    if len(ordered_bad) != WINDOW_SIZE:
        return None

    good_paths: List[str] = []
    for bad_path in ordered_bad:
        parts = list(Path(bad_path).parts)
        bad_idx = next((i for i, part in enumerate(parts) if part.lower() == "bad"), None)
        if bad_idx is None:
            return None
        parts[bad_idx] = "good"
        good_path = str(Path(*parts))
        if not Path(good_path).exists():
            return None
        good_paths.append(good_path)

    good_stack, names, resized_good = stack_frame_paths(good_paths)
    bad_stack, _, resized_bad = stack_frame_paths(ordered_bad)

    if bad_stack.shape[-2:] != good_stack.shape[-2:]:
        bad_stack = F.interpolate(bad_stack, size=good_stack.shape[-2:], mode="bilinear", align_corners=False)
        resized_bad = True

    mixed = good_stack.clone()
    center_idx = WINDOW_SIZE // 2
    mixed[center_idx] = bad_stack[center_idx]
    return mixed, names, bool(resized_good or resized_bad)


def build_window_from_video_frames(
    frames: Sequence[np.ndarray],
    center_index: int,
    win: int = WINDOW_SIZE,
) -> Tuple[torch.Tensor, int]:
    if len(frames) == 0:
        raise RuntimeError("Video has no decodable frames.")
    half = win // 2
    center = int(np.clip(center_index, 0, len(frames) - 1))
    selected = []
    for off in range(-half, half + 1):
        idx = int(np.clip(center + off, 0, len(frames) - 1))
        selected.append(frames[idx])
    stack = torch.stack(
        [to_float01(torch.from_numpy(frame).unsqueeze(0)) for frame in selected],
        dim=0,
    )
    return stack, center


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

    tensor = value
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == 3:
        tensor = tensor.unsqueeze(1)
    elif tensor.dim() == 5 and tensor.shape[1] == 1:
        tensor = tensor[:, 0]

    if tensor.dim() != 4:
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
    b, _, h, w = gain_map.shape
    device = gain_map.device
    dtype = gain_map.dtype

    yy = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w)
    apex_y = torch.tensor(-0.10, device=device, dtype=dtype)
    rr = torch.sqrt(xx * xx + (yy - apex_y) * (yy - apex_y))
    rr = rr / (rr.max() + EPS)
    rr = rr.clamp(0.0, 1.0)
    rr = rr.expand(b, 1, h, w)

    profile = gain_map.mean(dim=3, keepdim=True)
    grid_y = rr * 2.0 - 1.0
    grid_x = torch.zeros_like(grid_y)
    grid = torch.stack([grid_x.squeeze(1), grid_y.squeeze(1)], dim=-1)
    sector_gain = F.grid_sample(profile, grid, mode="bilinear", padding_mode="border", align_corners=True)

    valid = (center > 0.02).to(dtype)
    return sector_gain * valid + gain_map * (1.0 - valid)


def _apply_gain_geometry(gain_map: torch.Tensor, center: torch.Tensor, gain_geometry: str) -> torch.Tensor:
    mode = (gain_geometry or "auto").strip().lower()
    if mode in ("model", "none", "raw"):
        return gain_map
    if mode == "linear":
        return gain_map
    if mode == "auto":
        mode = "sector" if _detect_sector_like(center) else "linear"
    if mode == "sector":
        return _warp_gain_to_sector(gain_map, center)
    return gain_map


def recompute_prediction(
    pred: torch.Tensor,
    aux: Dict[str, Any],
    center: torch.Tensor,
    gain_amp: float,
    gain_gamma: float,
    blend_to_gain: float,
    suppress_residual: bool,
    gain_geometry: str = "auto",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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


def _normalized_depth_map(batch_size: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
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
        f"Input channel mismatch: model expects {model_in_ch}, UI prepared {frames_b.shape[2]} channels."
    )


@dataclass
class InferenceResult:
    center: np.ndarray
    prediction_raw: np.ndarray
    prediction_final: np.ndarray
    abs_diff: np.ndarray
    aux_maps: Dict[str, np.ndarray]
    elapsed_ms: float
    stats: Dict[str, float]


@dataclass
class StreamInferenceOutput:
    input_frames: np.ndarray
    prediction_raw: np.ndarray
    prediction_final: np.ndarray
    gain_maps: np.ndarray
    frame_latency_ms: np.ndarray
    source_fps: float
    target_fps: float
    effective_fps: float
    source_name: str


@torch.inference_mode()
def run_model_inference(
    model: torch.nn.Module,
    frames: torch.Tensor,
    model_in_ch: int,
    gain_amp: float,
    gain_gamma: float,
    blend_to_gain: float,
    suppress_residual: bool,
    gain_geometry: str,
) -> InferenceResult:
    t0 = time.perf_counter()

    frames_b = frames.unsqueeze(0).to(DEVICE)  # [1,T,1,H,W]
    center = frames_b[:, frames_b.shape[1] // 2, :1]
    model_input = _prepare_model_input(frames_b, model_in_ch)

    out = model(model_input)
    pred, aux = extract_pred_and_aux(out)
    pred = ensure_bchw(pred).clamp(0.0, 1.0)

    final_pred, gain_adjusted = recompute_prediction(
        pred=pred,
        aux=aux,
        center=center,
        gain_amp=gain_amp,
        gain_gamma=gain_gamma,
        blend_to_gain=blend_to_gain,
        suppress_residual=suppress_residual,
        gain_geometry=gain_geometry,
    )

    center_np = center[0, 0].detach().cpu().numpy().astype(np.float32)
    pred_raw_np = pred[0, 0].detach().cpu().numpy().astype(np.float32)
    pred_final_np = final_pred[0, 0].detach().cpu().numpy().astype(np.float32)
    abs_diff_np = np.abs(pred_final_np - center_np)

    aux_maps: Dict[str, np.ndarray] = {}
    for key in ("gain", "reflectance", "illum", "lowrank", "residual"):
        aux_value = get_aux_map(aux, key, pred.shape[-2:])
        if aux_value is not None:
            aux_maps[key] = aux_value[0, 0].detach().cpu().numpy().astype(np.float32)

    if gain_adjusted is not None:
        aux_maps["gain_adjusted"] = gain_adjusted[0, 0].detach().cpu().numpy().astype(np.float32)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stats = {
        "input_mean": float(center_np.mean()),
        "output_mean": float(pred_final_np.mean()),
        "input_std": float(center_np.std()),
        "output_std": float(pred_final_np.std()),
        "mean_abs_delta": float(abs_diff_np.mean()),
        "max_abs_delta": float(abs_diff_np.max()),
    }

    return InferenceResult(
        center=center_np,
        prediction_raw=pred_raw_np,
        prediction_final=pred_final_np,
        abs_diff=abs_diff_np,
        aux_maps=aux_maps,
        elapsed_ms=elapsed_ms,
        stats=stats,
    )


def _to_gray_float01(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            gray = arr[:, :, 0]
        elif arr.shape[2] == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            gray = np.mean(arr, axis=2)
    else:
        raise RuntimeError(f"Unsupported frame shape for stream input: {arr.shape}")

    if gray.dtype == np.uint8:
        out = gray.astype(np.float32) / 255.0
    elif gray.dtype == np.uint16:
        out = gray.astype(np.float32) / 65535.0
    else:
        out = gray.astype(np.float32)
        lo = float(np.min(out))
        hi = float(np.max(out))
        if hi > 1.0 or lo < 0.0:
            if lo >= 0.0 and hi <= 255.0:
                out = out / 255.0
            else:
                out = (out - lo) / max(hi - lo, EPS)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


@torch.inference_mode()
def run_realtime_stream_inference(
    model: torch.nn.Module,
    source: Union[int, str, Path],
    *,
    model_in_ch: int,
    gain_amp: float,
    gain_gamma: float,
    blend_to_gain: float,
    suppress_residual: bool,
    gain_geometry: str,
    window_size: int = WINDOW_SIZE,
    max_frames: Optional[int] = None,
    simulate_realtime: bool = False,
    simulate_fps: Optional[float] = None,
    loop_video: bool = False,
    on_frame_result: Optional[Callable[[int, InferenceResult], bool]] = None,
) -> StreamInferenceOutput:
    """Run frame-by-frame streaming inference.

    `source` can be either a capture index (e.g., 0 for frame grabber/camera) or a video path.
    For file-based testing, set `simulate_realtime=True` (optionally with `simulate_fps`) to
    pace frame reads like a live stream.
    """
    source_arg: Union[int, str]
    source_name: str
    if isinstance(source, Path):
        source_arg = str(source)
        source_name = str(source)
    elif isinstance(source, (int, np.integer)):
        source_arg = int(source)
        source_name = f"capture:{int(source)}"
    else:
        source_arg = str(source)
        source_name = str(source)

    cap = cv2.VideoCapture(source_arg)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open stream source: {source_name}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(src_fps) or src_fps <= 0.0:
        src_fps = 25.0
    tgt_fps = float(simulate_fps) if (simulate_fps is not None and simulate_fps > 0.0) else src_fps
    if tgt_fps <= 0.0:
        tgt_fps = 25.0

    win = _normalize_odd_window_size(window_size, minimum=1, fallback=1)

    history: List[np.ndarray] = []
    input_frames: List[np.ndarray] = []
    pred_raw_frames: List[np.ndarray] = []
    pred_final_frames: List[np.ndarray] = []
    gain_frames: List[np.ndarray] = []
    latency_ms: List[float] = []

    frame_idx = 0
    t_start = time.perf_counter()
    next_deadline = t_start
    while True:
        if max_frames is not None and frame_idx >= int(max_frames):
            break

        ok, frame = cap.read()
        if not ok:
            if loop_video and isinstance(source_arg, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                ok, frame = cap.read()
            if not ok:
                break

        gray = _to_gray_float01(frame)
        # Keep only the most recent frames required for the temporal inference window.
        history.append(gray)
        if len(history) > win:
            history = history[-win:]

        stack, _ = build_window_from_video_frames(history, len(history) - 1, win=win)
        result = run_model_inference(
            model=model,
            frames=stack,
            model_in_ch=int(model_in_ch),
            gain_amp=float(gain_amp),
            gain_gamma=float(gain_gamma),
            blend_to_gain=float(blend_to_gain),
            suppress_residual=bool(suppress_residual),
            gain_geometry=str(gain_geometry),
        )

        input_frames.append(result.center)
        pred_raw_frames.append(result.prediction_raw)
        pred_final_frames.append(result.prediction_final)
        gain_frame = result.aux_maps.get("gain_adjusted")
        if gain_frame is None:
            gain_frame = result.aux_maps.get("gain")
        if gain_frame is None:
            gain_frame = np.clip(result.prediction_final / np.clip(result.center, EPS, None), 0.05, 20.0)
        gain_frames.append(np.asarray(gain_frame, dtype=np.float32))
        latency_ms.append(float(result.elapsed_ms))

        if on_frame_result is not None:
            keep_going = bool(on_frame_result(frame_idx, result))
            if not keep_going:
                break

        frame_idx += 1

        if simulate_realtime:
            next_deadline += 1.0 / tgt_fps
            sleep_s = next_deadline - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_deadline = time.perf_counter()

    cap.release()

    if not input_frames:
        raise RuntimeError("Stream ended before any frame could be processed.")

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    eff_fps = float(len(input_frames)) / elapsed
    return StreamInferenceOutput(
        input_frames=np.stack(input_frames, axis=0).astype(np.float32, copy=False),
        prediction_raw=np.stack(pred_raw_frames, axis=0).astype(np.float32, copy=False),
        prediction_final=np.stack(pred_final_frames, axis=0).astype(np.float32, copy=False),
        gain_maps=np.stack(gain_frames, axis=0).astype(np.float32, copy=False),
        frame_latency_ms=np.asarray(latency_ms, dtype=np.float32),
        source_fps=float(src_fps),
        target_fps=float(tgt_fps),
        effective_fps=float(eff_fps),
        source_name=source_name,
    )


def to_uint8_image(img: np.ndarray, normalize: bool = False) -> np.ndarray:
    arr_raw = np.asarray(img)
    if arr_raw.ndim == 3 and arr_raw.shape[0] in (1, 3, 4):
        arr_raw = np.moveaxis(arr_raw, 0, -1)
    if arr_raw.ndim == 3 and arr_raw.shape[-1] == 1:
        arr_raw = arr_raw[..., 0]

    arr = arr_raw.astype(np.float32)
    if normalize:
        vmin = float(arr.min())
        vmax = float(arr.max())
        if vmax - vmin > EPS:
            arr = (arr - vmin) / (vmax - vmin)
        else:
            arr = np.zeros_like(arr)
    else:
        if np.issubdtype(arr_raw.dtype, np.integer) and arr.max() > 1.0:
            arr = arr / 255.0
        elif arr.max() > 1.0 or arr.min() < 0.0:
            arr = np.clip(arr, 0.0, 1.0)

    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


def normalize_gain_for_vis_np(gain_map: np.ndarray, gain_min: float, gain_max: float) -> np.ndarray:
    gmin = float(gain_min)
    gmax = float(gain_max)
    if gmin > gmax:
        gmin, gmax = gmax, gmin
    den = max(gmax - gmin, EPS)
    arr = np.asarray(gain_map, dtype=np.float32)
    return np.clip((arr - gmin) / den, 0.0, 1.0).astype(np.float32, copy=False)


def normalize_gain_auto_vis_np(gain_map: np.ndarray, q_low: float = 2.0, q_high: float = 98.0) -> np.ndarray:
    arr = np.asarray(gain_map, dtype=np.float32)
    lo = float(np.percentile(arr, q_low))
    hi = float(np.percentile(arr, q_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or (hi - lo) <= EPS:
        lo = float(arr.min())
        hi = float(arr.max())
    den = max(hi - lo, EPS)
    return np.clip((arr - lo) / den, 0.0, 1.0).astype(np.float32, copy=False)


def to_qpixmap(img: np.ndarray, normalize: bool = False) -> QtGui.QPixmap:
    arr = to_uint8_image(img, normalize=normalize)
    if arr.ndim == 2:
        h, w = arr.shape
        qimg = QtGui.QImage(arr.data, w, h, arr.strides[0], QtGui.QImage.Format.Format_Grayscale8).copy()
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, _ = arr.shape
        qimg = QtGui.QImage(arr.data, w, h, arr.strides[0], QtGui.QImage.Format.Format_RGB888).copy()
    else:
        raise ValueError(f"Unsupported image shape for display: {arr.shape}")
    return QtGui.QPixmap.fromImage(qimg)


class ImagePanel(QtWidgets.QFrame):
    def __init__(
        self,
        title: str,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        smooth_scaling: bool = True,
    ) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QtGui.QPixmap] = None
        self._smooth_scaling = bool(smooth_scaling)

        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.title_label = QtWidgets.QLabel(title)
        self.title_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("font-weight: 600;")

        self.image_label = QtWidgets.QLabel("No image")
        self.image_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(220, 150)
        self.image_label.setStyleSheet("background: #0f172a; color: #cbd5e1; border: 1px solid #475569;")

        layout.addWidget(self.title_label)
        layout.addWidget(self.image_label, 1)

    def set_image(self, img: np.ndarray, normalize: bool = False) -> None:
        self._pixmap = to_qpixmap(img, normalize=normalize)
        self._refresh()

    def clear_image(self, text: str = "No image") -> None:
        self._pixmap = None
        self.image_label.setPixmap(QtGui.QPixmap())
        self.image_label.setText(text)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap is None:
            return
        transform_mode = (
            QtCore.Qt.TransformationMode.SmoothTransformation
            if self._smooth_scaling
            else QtCore.Qt.TransformationMode.FastTransformation
        )
        scaled = self._pixmap.scaled(
            self.image_label.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            transform_mode,
        )
        self.image_label.setPixmap(scaled)

class InferenceWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.model: Optional[torch.nn.Module] = None
        self.model_meta: Optional[Dict[str, Any]] = None
        self.video_frames: Optional[List[np.ndarray]] = None
        self.video_path: Optional[str] = None
        self.video_fps: float = 25.0
        self.input_frames: Optional[torch.Tensor] = None
        self.input_context_mode: str = "none"
        self.last_result: Optional[InferenceResult] = None
        self.last_video_output: Optional[VideoInferenceOutput] = None
        self.last_video_codec: str = "mp4v"
        self.last_enhanced_fps: Optional[float] = None
        self.video_compare_index: int = 0
        self.video_compare_timer = QtCore.QTimer(self)
        self.video_compare_timer.timeout.connect(self._on_video_timer_tick)

        self._build_ui()
        self._update_action_states()

    @contextmanager
    def _busy_cursor(self):
        """Apply a wait cursor for longer operations and always restore it."""
        self._set_busy(True)
        try:
            yield
        finally:
            if QtWidgets.QApplication.overrideCursor() is not None:
                self._set_busy(False)

    def _current_model_in_ch(self) -> int:
        if isinstance(self.model_meta, dict):
            try:
                return max(1, int(self.model_meta.get("in_ch", 1)))
            except Exception:
                pass
        return 1

    def _gain_train_vis_stats(self, gain_map: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
        gmin, gmax = self._gain_vis_bounds()
        train_vis = normalize_gain_for_vis_np(gain_map, gmin, gmax)
        span = _percentile_span(train_vis, q_low=5.0, q_high=95.0)
        return train_vis, span, gmin, gmax

    @staticmethod
    def _clear_gain_panel(panel: ImagePanel, title: str, message: str) -> None:
        panel.title_label.setText(title)
        panel.clear_image(message)

    def _gain_vis_bounds(self) -> Tuple[float, float]:
        gmin = 0.6
        gmax = 1.6
        if isinstance(self.model_meta, dict):
            try:
                gmin = float(self.model_meta.get("gain_min", gmin))
                gmax = float(self.model_meta.get("gain_max", gmax))
            except Exception:
                gmin, gmax = 0.6, 1.6
        if gmin > gmax:
            gmin, gmax = gmax, gmin
        return gmin, gmax

    def _prepare_gain_map_display(
        self,
        gain_map: np.ndarray,
        *,
        title_prefix: str = "Gain map",
    ) -> Tuple[np.ndarray, str]:
        train_vis, span, gmin, gmax = self._gain_train_vis_stats(gain_map)
        if span < GAIN_AUTO_VIS_SPAN_THRESHOLD:
            title = f"{title_prefix} (auto-contrast preview; train-scale [{gmin:.2f},{gmax:.2f}])"
            return normalize_gain_auto_vis_np(gain_map), title
        title = f"{title_prefix} (train-scale [{gmin:.2f},{gmax:.2f}])"
        return train_vis, title

    def _is_gain_map_display_enabled(self) -> bool:
        return bool(getattr(self, "show_gain_map_cb", None) and self.show_gain_map_cb.isChecked())

    def _update_single_gain_panel(self, result: InferenceResult) -> Tuple[Optional[np.ndarray], Optional[float]]:
        raw_gain = result.aux_maps.get("gain")
        gain_train_vis_span: Optional[float] = None
        show_gain = self._is_gain_map_display_enabled()

        if raw_gain is not None:
            train_vis, gain_train_vis_span, gmin, gmax = self._gain_train_vis_stats(raw_gain)
            if show_gain:
                if gain_train_vis_span < GAIN_AUTO_VIS_SPAN_THRESHOLD:
                    # Low-contrast train-scale previews can hide TGC bands; show an auto-contrast preview instead.
                    self.panel_gain.title_label.setText(
                        f"Gain map (raw, auto-contrast preview; train-scale [{gmin:.2f},{gmax:.2f}])"
                    )
                    self.panel_gain.set_image(normalize_gain_auto_vis_np(raw_gain), normalize=False)
                else:
                    self.panel_gain.title_label.setText(f"Gain map (raw, train-scale [{gmin:.2f},{gmax:.2f}])")
                    self.panel_gain.set_image(train_vis, normalize=False)
        else:
            gain_img = result.aux_maps.get("gain_adjusted")
            if show_gain:
                if gain_img is not None:
                    self.panel_gain.title_label.setText("Gain map (post-processed)")
                    self.panel_gain.set_image(gain_img, normalize=True)
                else:
                    self._clear_gain_panel(self.panel_gain, "Gain map", "No gain map available")

        if not show_gain:
            self._clear_gain_panel(self.panel_gain, "Gain map", "Gain map display disabled")

        return raw_gain, gain_train_vis_span

    def _update_video_summary_gain_panel(self, output: VideoInferenceOutput, frame_index: int) -> None:
        if not self._is_gain_map_display_enabled():
            self._clear_gain_panel(self.panel_gain, "Gain map (video)", "Gain map display disabled")
            return
        gain_vis, gain_title = self._prepare_gain_map_display(
            output.gain_stabilized[frame_index],
            title_prefix="Gain map (video)",
        )
        self.panel_gain.title_label.setText(gain_title)
        self.panel_gain.set_image(gain_vis, normalize=False)

    def _on_show_gain_map_toggled(self, checked: bool) -> None:
        visible = bool(checked)
        if hasattr(self, "panel_gain"):
            self.panel_gain.setVisible(visible)
        if hasattr(self, "video_gain_panel"):
            self.video_gain_panel.setVisible(visible)

        if not visible:
            if hasattr(self, "panel_gain"):
                self._clear_gain_panel(self.panel_gain, "Gain map", "Gain map display disabled")
            if hasattr(self, "video_gain_panel"):
                self._clear_gain_panel(self.video_gain_panel, "Gain map (stabilized)", "Gain map display disabled")
            return

        if self.last_video_output is not None:
            total = int(self.last_video_output.input_frames.shape[0]) if self.last_video_output.input_frames.ndim == 3 else 0
            if total > 0:
                idx = int(np.clip(self.video_compare_index, 0, total - 1))
                self._update_video_summary_gain_panel(self.last_video_output, idx)
                self._set_video_compare_frame(idx)
            return

        if self.last_result is not None:
            self._update_single_gain_panel(self.last_result)

    def _build_ui(self) -> None:
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.resize(1500, 900)

        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        left = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        left.setFixedWidth(430)

        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        root.addWidget(left)
        root.addWidget(right, 1)

        self._build_model_group(left_layout)
        self._build_input_group(left_layout)
        self._build_post_group(left_layout)
        self._build_action_group(left_layout)
        left_layout.addStretch(1)

        self.tabs = QtWidgets.QTabWidget()
        right_layout.addWidget(self.tabs, 1)
        self._build_tabs()

        self.statusBar().showMessage("Ready")

    def _set_enhanced_fps_display(self, fps: Optional[float], mode: str = "") -> None:
        value: Optional[float]
        if fps is None or not np.isfinite(float(fps)) or float(fps) <= 0.0:
            value = None
        else:
            value = float(fps)
        self.last_enhanced_fps = value
        if not hasattr(self, "stream_fps_label"):
            return
        if value is None:
            self.stream_fps_label.setText("Enhanced stream FPS: -")
            return
        suffix = f" ({mode})" if mode else ""
        self.stream_fps_label.setText(f"Enhanced stream FPS: {value:.2f}{suffix}")

    def _build_model_group(self, parent: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("Model")
        layout = QtWidgets.QVBoxLayout(box)

        self.load_ckpt_button = QtWidgets.QPushButton("Load checkpoint")
        self.load_ckpt_button.clicked.connect(self._load_checkpoint)

        self.prefer_ema_cb = QtWidgets.QCheckBox("Prefer EMA weights when available")
        self.prefer_ema_cb.setChecked(True)

        self.model_info = QtWidgets.QPlainTextEdit("No checkpoint loaded.")
        self.model_info.setObjectName("infoText")
        self.model_info.setReadOnly(True)
        self.model_info.setFixedHeight(120)
        self.model_info.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.model_info.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.model_info.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        layout.addWidget(self.load_ckpt_button)
        layout.addWidget(self.prefer_ema_cb)
        layout.addWidget(self.model_info)
        parent.addWidget(box)

    def _build_input_group(self, parent: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("Input")
        layout = QtWidgets.QVBoxLayout(box)

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("Input mode:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["Video clip", "5 frames"])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_combo, 1)

        self.load_input_button = QtWidgets.QPushButton("Load input")
        self.load_input_button.clicked.connect(self._load_input)

        self.input_info = QtWidgets.QPlainTextEdit("No input loaded.")
        self.input_info.setObjectName("infoText")
        self.input_info.setReadOnly(True)
        self.input_info.setFixedHeight(72)
        self.input_info.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.input_info.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.input_info.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self.video_controls = QtWidgets.QWidget()
        video_layout = QtWidgets.QVBoxLayout(self.video_controls)
        video_layout.setContentsMargins(0, 0, 0, 0)
        self.center_label = QtWidgets.QLabel("Center frame: -")
        self.center_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.center_slider.setSingleStep(1)
        self.center_slider.valueChanged.connect(self._on_center_slider_changed)
        video_layout.addWidget(self.center_label)
        video_layout.addWidget(self.center_slider)

        self.use_paired_context_cb = QtWidgets.QCheckBox("Use paired good context when available")
        self.use_paired_context_cb.setChecked(True)
        self.use_paired_context_cb.setVisible(False)
        self.use_paired_context_cb.setToolTip(
            "5-frames mode only: if selected files come from .../bad/... and matching .../good/... exists, "
            "use good neighbors + bad center to match training input structure."
        )

        layout.addLayout(mode_row)
        layout.addWidget(self.load_input_button)
        layout.addWidget(self.video_controls)
        layout.addWidget(self.use_paired_context_cb)
        layout.addWidget(self.input_info)
        parent.addWidget(box)

    def _build_post_group(self, parent: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("Post-processing")
        box.setObjectName("postGroup")
        box_layout = QtWidgets.QVBoxLayout(box)
        box_layout.setContentsMargins(6, 6, 6, 6)
        box_layout.setSpacing(0)

        self.post_scroll = QtWidgets.QScrollArea()
        self.post_scroll.setWidgetResizable(True)
        self.post_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.post_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.post_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        post_content = QtWidgets.QWidget()
        layout = QtWidgets.QFormLayout(post_content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(10)
        layout.setVerticalSpacing(6)

        self.gain_amp = QtWidgets.QDoubleSpinBox()
        self.gain_amp.setRange(0.0, 3.0)
        self.gain_amp.setSingleStep(0.05)
        self.gain_amp.setValue(1.5)

        self.gain_gamma = QtWidgets.QDoubleSpinBox()
        self.gain_gamma.setRange(0.25, 3.0)
        self.gain_gamma.setSingleStep(0.05)
        self.gain_gamma.setValue(1.05)

        self.blend = QtWidgets.QDoubleSpinBox()
        self.blend.setRange(0.0, 1.0)
        self.blend.setSingleStep(0.05)
        self.blend.setValue(0.6)

        self.gain_geometry = QtWidgets.QComboBox()
        self.gain_geometry.addItems(["Model", "Auto", "Linear", "Sector"])
        self.gain_geometry.setCurrentText("Model")
        self.gain_geometry.setToolTip(
            "Model = checkpoint-native gain map (recommended). "
            "Sector = additional radial post-warp for visualization/processing."
        )

        self.suppress_residual = QtWidgets.QCheckBox("Suppress additive residual")
        self.suppress_residual.setChecked(False)

        self.show_gain_map_cb = QtWidgets.QCheckBox("Show gain map (video + streaming)")
        self.show_gain_map_cb.setChecked(True)
        self.show_gain_map_cb.toggled.connect(self._on_show_gain_map_toggled)

        self.stab_enable = QtWidgets.QCheckBox("Enable temporal gain stabilization")
        self.stab_enable.setChecked(True)

        self.alpha_min = QtWidgets.QDoubleSpinBox()
        self.alpha_min.setRange(0.0, 1.0)
        self.alpha_min.setSingleStep(0.01)
        self.alpha_min.setValue(0.12)

        self.alpha_max = QtWidgets.QDoubleSpinBox()
        self.alpha_max.setRange(0.0, 1.0)
        self.alpha_max.setSingleStep(0.01)
        self.alpha_max.setValue(0.65)

        self.alpha_base = QtWidgets.QDoubleSpinBox()
        self.alpha_base.setRange(0.0, 1.0)
        self.alpha_base.setSingleStep(0.01)
        self.alpha_base.setValue(0.30)

        self.motion_sensitivity = QtWidgets.QDoubleSpinBox()
        self.motion_sensitivity.setRange(0.0, 40.0)
        self.motion_sensitivity.setSingleStep(0.5)
        self.motion_sensitivity.setValue(8.0)

        self.stab_gain_min = QtWidgets.QDoubleSpinBox()
        self.stab_gain_min.setRange(0.01, 20.0)
        self.stab_gain_min.setSingleStep(0.05)
        self.stab_gain_min.setValue(0.25)

        self.stab_gain_max = QtWidgets.QDoubleSpinBox()
        self.stab_gain_max.setRange(0.05, 50.0)
        self.stab_gain_max.setSingleStep(0.05)
        self.stab_gain_max.setValue(4.0)

        self.profile_kernel = QtWidgets.QSpinBox()
        self.profile_kernel.setRange(1, 51)
        self.profile_kernel.setSingleStep(2)
        self.profile_kernel.setValue(9)

        self.video_batch_size = QtWidgets.QSpinBox()
        self.video_batch_size.setRange(1, 64)
        self.video_batch_size.setValue(8)

        self.video_codec = QtWidgets.QLineEdit("mp4v")
        self.video_codec.setMaxLength(4)

        layout.addRow("Gain amplitude", self.gain_amp)
        layout.addRow("Gain gamma", self.gain_gamma)
        layout.addRow("Blend gain-only", self.blend)
        layout.addRow("Gain geometry", self.gain_geometry)
        layout.addRow(self.suppress_residual)
        layout.addRow(self.show_gain_map_cb)
        layout.addRow(self.stab_enable)
        layout.addRow("Alpha min", self.alpha_min)
        layout.addRow("Alpha max", self.alpha_max)
        layout.addRow("Alpha base", self.alpha_base)
        layout.addRow("Motion sensitivity", self.motion_sensitivity)
        layout.addRow("Stabilize gain min", self.stab_gain_min)
        layout.addRow("Stabilize gain max", self.stab_gain_max)
        layout.addRow("Profile kernel", self.profile_kernel)
        layout.addRow("Video batch size", self.video_batch_size)
        layout.addRow("Video codec", self.video_codec)
        self.post_scroll.setWidget(post_content)
        box_layout.addWidget(self.post_scroll)
        parent.addWidget(box, 1)

    def _build_action_group(self, parent: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("Actions")
        layout = QtWidgets.QVBoxLayout(box)

        self.run_button = QtWidgets.QPushButton("Run inference")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self._run_inference)

        self.run_full_video_button = QtWidgets.QPushButton("Process full video")
        self.run_full_video_button.clicked.connect(self._run_full_video)

        self.save_png_button = QtWidgets.QPushButton("Save corrected PNG")
        self.save_png_button.clicked.connect(self._save_png)

        self.save_video_button = QtWidgets.QPushButton("Save corrected video")
        self.save_video_button.clicked.connect(self._save_video)

        self.save_bundle_button = QtWidgets.QPushButton("Save diagnostics bundle (.npz)")
        self.save_bundle_button.clicked.connect(self._save_bundle)

        self.stream_fps_label = QtWidgets.QLabel("Enhanced stream FPS: -")
        self.stream_fps_label.setWordWrap(True)
        self.stream_fps_label.setToolTip(
            "Measured wall-clock enhancement throughput (frames per second)."
        )

        layout.addWidget(self.run_button)
        layout.addWidget(self.run_full_video_button)
        layout.addWidget(self.save_png_button)
        layout.addWidget(self.save_video_button)
        layout.addWidget(self.save_bundle_button)
        layout.addWidget(self.stream_fps_label)
        parent.addWidget(box)

    def _build_tabs(self) -> None:
        self.input_tab = QtWidgets.QWidget()
        input_layout = QtWidgets.QHBoxLayout(self.input_tab)
        self.input_panels: List[ImagePanel] = []
        for i in range(WINDOW_SIZE):
            panel = ImagePanel(f"Frame {i + 1}")
            self.input_panels.append(panel)
            input_layout.addWidget(panel)
        self.tabs.addTab(self.input_tab, "Input Window")

        self.result_tab = QtWidgets.QWidget()
        result_layout = QtWidgets.QGridLayout(self.result_tab)
        self.panel_input = ImagePanel("Input center")
        self.panel_raw = ImagePanel("Raw prediction")
        self.panel_final = ImagePanel("Final prediction")
        self.panel_diff = ImagePanel("Absolute difference")
        self.panel_gain = ImagePanel("Gain map", smooth_scaling=False)
        self.panel_gain.setVisible(self._is_gain_map_display_enabled())

        result_layout.addWidget(self.panel_input, 0, 0)
        result_layout.addWidget(self.panel_raw, 0, 1)
        result_layout.addWidget(self.panel_final, 1, 0)
        result_layout.addWidget(self.panel_diff, 1, 1)
        result_layout.addWidget(self.panel_gain, 2, 0, 1, 2)
        self.tabs.addTab(self.result_tab, "Results")

        self.diag_tab = QtWidgets.QWidget()
        diag_layout = QtWidgets.QVBoxLayout(self.diag_tab)
        self.diag_text = QtWidgets.QPlainTextEdit()
        self.diag_text.setObjectName("diagText")
        self.diag_text.setReadOnly(True)
        diag_layout.addWidget(self.diag_text)
        self.tabs.addTab(self.diag_tab, "Diagnostics")

        self.video_tab = QtWidgets.QWidget()
        video_layout = QtWidgets.QVBoxLayout(self.video_tab)
        compare_layout = QtWidgets.QGridLayout()
        self.video_before_panel = ImagePanel("Before (input)")
        self.video_after_panel = ImagePanel("After (processed)")
        self.video_gain_panel = ImagePanel("Gain map (stabilized)", smooth_scaling=False)
        self.video_gain_panel.setVisible(self._is_gain_map_display_enabled())
        compare_layout.addWidget(self.video_before_panel, 0, 0)
        compare_layout.addWidget(self.video_after_panel, 0, 1)
        compare_layout.addWidget(self.video_gain_panel, 1, 0, 1, 2)
        video_layout.addLayout(compare_layout, 1)

        controls_layout = QtWidgets.QHBoxLayout()
        self.video_play_button = QtWidgets.QPushButton("Play")
        self.video_play_button.clicked.connect(self._toggle_video_playback)
        self.video_stop_button = QtWidgets.QPushButton("Stop")
        self.video_stop_button.clicked.connect(self._stop_video_playback)
        self.video_frame_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.video_frame_slider.setRange(0, 0)
        self.video_frame_slider.valueChanged.connect(self._on_video_frame_slider_changed)
        self.video_frame_label = QtWidgets.QLabel("Frame 0 / 0")

        controls_layout.addWidget(self.video_play_button)
        controls_layout.addWidget(self.video_stop_button)
        controls_layout.addWidget(self.video_frame_slider, 1)
        controls_layout.addWidget(self.video_frame_label)
        video_layout.addLayout(controls_layout)

        self.tabs.addTab(self.video_tab, "Video Compare")

    def _on_mode_changed(self, _index: int) -> None:
        is_video = self.mode_combo.currentText() == "Video clip"
        self.video_controls.setVisible(is_video)
        self.use_paired_context_cb.setVisible(not is_video)
        self._clear_input()

    def _clear_input(self) -> None:
        self._stop_video_playback()
        self.video_frames = None
        self.video_path = None
        self.video_fps = 25.0
        self.input_frames = None
        self.input_context_mode = "none"
        self.last_result = None
        self.last_video_output = None
        self.video_compare_index = 0
        self._set_enhanced_fps_display(None)
        self.input_info.setPlainText("No input loaded.")
        if hasattr(self, "input_panels"):
            for panel in self.input_panels:
                panel.clear_image()
        if hasattr(self, "panel_input"):
            self.panel_input.clear_image()
            self.panel_raw.clear_image()
            self.panel_final.clear_image()
            self.panel_diff.clear_image()
            self.panel_gain.clear_image()
        if hasattr(self, "video_before_panel"):
            self.video_before_panel.clear_image()
            self.video_after_panel.clear_image()
            self.video_gain_panel.clear_image()
            self.video_frame_slider.setRange(0, 0)
            self.video_frame_slider.setValue(0)
            self.video_frame_label.setText("Frame 0 / 0")
        if hasattr(self, "diag_text"):
            self.diag_text.clear()
        self._update_action_states()

    def _update_action_states(self) -> None:
        has_model = self.model is not None
        has_input = self.input_frames is not None
        has_result = self.last_result is not None
        has_video = self.video_frames is not None and self.mode_combo.currentText() == "Video clip"
        has_video_result = self.last_video_output is not None

        self.run_button.setEnabled(has_model and has_input)
        self.run_full_video_button.setEnabled(has_model and has_video)
        self.save_png_button.setEnabled(has_result)
        self.save_video_button.setEnabled(has_video_result)
        self.save_bundle_button.setEnabled(has_result)
        if hasattr(self, "video_play_button"):
            self.video_play_button.setEnabled(has_video_result)
            self.video_stop_button.setEnabled(has_video_result)
            self.video_frame_slider.setEnabled(has_video_result)

    def _set_busy(self, busy: bool) -> None:
        if busy:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _load_checkpoint(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select checkpoint",
            "",
            "Checkpoint files (*.pt *.pth)",
        )
        if not path:
            return

        try:
            with self._busy_cursor():
                self.model, self.model_meta = load_model_from_checkpoint(
                    path,
                    prefer_ema=self.prefer_ema_cb.isChecked(),
                )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Checkpoint error", str(exc))
            self.model = None
            self.model_meta = None
            self.model_info.setPlainText("No checkpoint loaded.")
            self._update_action_states()
            return

        info = [
            f"Path: {Path(path).name}",
            f"Kind: {self.model_meta['model_kind']}",
            f"Weights: {self.model_meta['state_source']}",
            f"Params: {self.model_meta['params']:,}",
            f"Input channels: {self.model_meta.get('in_ch', 1)}",
            f"TGC geometry: {self.model_meta.get('tgc_geometry', 'unknown')}",
            f"Gain TGC bias: {self.model_meta.get('gain_tgc_bias', 'n/a')}",
            f"Gain range: [{self.model_meta.get('gain_min', 0.6):.2f}, {self.model_meta.get('gain_max', 1.6):.2f}]",
            f"Device: {DEVICE.type.upper()}",
        ]
        if isinstance(self.model_meta.get("epoch"), int):
            info.append(f"Epoch: {self.model_meta['epoch']}")
        if self.model_meta.get("config_path"):
            info.append(f"Config: {Path(self.model_meta['config_path']).name}")

        if self.model_meta["missing_keys"]:
            info.append(f"Missing keys: {len(self.model_meta['missing_keys'])}")
        if self.model_meta["unexpected_keys"]:
            info.append(f"Unexpected keys: {len(self.model_meta['unexpected_keys'])}")
        if (
            self.model_meta.get("model_kind") == "geogain"
            and self.model_meta.get("state_source") == "ema_G"
        ):
            info.append("Hint: if bands look too flat, disable 'Prefer EMA weights' and reload.")

        self.model_info.setPlainText("\n".join(info))
        if hasattr(self, "gain_geometry"):
            self.gain_geometry.setCurrentText("Model")
        self.last_result = None
        self.last_video_output = None
        self.statusBar().showMessage("Checkpoint loaded", 3000)
        self._update_action_states()

    def _load_input(self) -> None:
        if self.mode_combo.currentText() == "Video clip":
            self._load_video_input()
        else:
            self._load_frame_input()

    def _load_video_input(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select video",
            "",
            "Video files (*.mp4 *.avi *.mov *.mkv)",
        )
        if not path:
            return

        try:
            with self._busy_cursor():
                frames, fps = decode_video_to_gray_frames_with_fps(path)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Video error", str(exc))
            return

        self.video_frames = frames
        self.video_path = path
        self.video_fps = float(fps)
        self.last_video_output = None
        half = WINDOW_SIZE // 2
        if len(frames) >= WINDOW_SIZE:
            slider_min = half
            slider_max = len(frames) - half - 1
            default_center = min(max(len(frames) // 2, slider_min), slider_max)
        else:
            slider_min = 0
            slider_max = len(frames) - 1
            default_center = len(frames) // 2

        self.center_slider.blockSignals(True)
        self.center_slider.setMinimum(slider_min)
        self.center_slider.setMaximum(slider_max)
        self.center_slider.setValue(default_center)
        self.center_slider.blockSignals(False)

        self._apply_video_window(default_center)
        self.input_info.setPlainText(
            f"Loaded video: {Path(path).name} | Frames: {len(frames)} | FPS: {self.video_fps:.2f} | "
            f"Window centered at {default_center}."
        )
        self.statusBar().showMessage("Video loaded", 3000)

    def _apply_video_window(self, center: int) -> None:
        if not self.video_frames:
            return

        stack, used_center = build_window_from_video_frames(self.video_frames, center, WINDOW_SIZE)
        self.input_frames = stack
        self.input_context_mode = "video_bad_window"

        half = WINDOW_SIZE // 2
        window = []
        for off in range(-half, half + 1):
            idx = int(np.clip(used_center + off, 0, len(self.video_frames) - 1))
            window.append(self.video_frames[idx])
        for idx, panel in enumerate(self.input_panels):
            panel.set_image(window[idx], normalize=False)

        self.center_label.setText(f"Center frame: {used_center}")
        self._update_action_states()

    def _on_center_slider_changed(self, value: int) -> None:
        self._apply_video_window(value)

    def _load_frame_input(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select exactly 5 frames",
            "",
            "Image files (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if not paths:
            return

        if len(paths) != WINDOW_SIZE:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid selection",
                f"Please select exactly {WINDOW_SIZE} frames.",
            )
            return

        used_paired_context = False
        try:
            stack, names, resized_any = stack_frame_paths(paths)
            if self.use_paired_context_cb.isChecked():
                paired = try_stack_paired_train_style_from_bad_paths(paths)
                if paired is not None:
                    stack, names, resized_any = paired
                    used_paired_context = True
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Frame error", str(exc))
            return

        self.video_frames = None
        self.video_path = None
        self.last_video_output = None
        self.input_frames = stack
        self.input_context_mode = "paired_train_style" if used_paired_context else "raw_frames"

        for idx, panel in enumerate(self.input_panels):
            panel.set_image(stack[idx, 0].detach().cpu().numpy(), normalize=False)

        note = f"Loaded frames (sorted by filename): {', '.join(names)}"
        if resized_any:
            note += " | Some frames were resized to match the first frame."
        if used_paired_context:
            note += " | Paired context applied: neighbors from matching good/, center from selected bad/."
        self.input_info.setPlainText(note)
        self.statusBar().showMessage("Frame window loaded", 3000)
        self._update_action_states()

    def _run_inference(self) -> None:
        if self.model is None or self.input_frames is None:
            return

        try:
            with self._busy_cursor():
                result = run_model_inference(
                    model=self.model,
                    frames=self.input_frames,
                    model_in_ch=self._current_model_in_ch(),
                    gain_amp=float(self.gain_amp.value()),
                    gain_gamma=float(self.gain_gamma.value()),
                    blend_to_gain=float(self.blend.value()),
                    suppress_residual=bool(self.suppress_residual.isChecked()),
                    gain_geometry=str(self.gain_geometry.currentText()).lower(),
                )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Inference error", str(exc))
            return

        self.last_result = result
        self._set_enhanced_fps_display(1000.0 / max(result.elapsed_ms, 1e-6), mode="single")
        self._render_result(result)
        self._update_action_states()
        self.statusBar().showMessage(f"Inference complete ({result.elapsed_ms:.1f} ms)", 4000)

    def _collect_video_postprocess_options(self) -> VideoPostprocessOptions:
        return VideoPostprocessOptions(
            gain_amp=float(self.gain_amp.value()),
            gain_gamma=float(self.gain_gamma.value()),
            blend_to_gain=float(self.blend.value()),
            suppress_residual=bool(self.suppress_residual.isChecked()),
            gain_geometry=str(self.gain_geometry.currentText()).lower(),
        )

    def _collect_stabilization_options(self) -> VideoStabilizationOptions:
        return VideoStabilizationOptions(
            enabled=bool(self.stab_enable.isChecked()),
            alpha_min=float(self.alpha_min.value()),
            alpha_max=float(self.alpha_max.value()),
            alpha_base=float(self.alpha_base.value()),
            motion_sensitivity=float(self.motion_sensitivity.value()),
            gain_min=float(self.stab_gain_min.value()),
            gain_max=float(self.stab_gain_max.value()),
            profile_kernel=int(self.profile_kernel.value()),
        )

    def _run_full_video(self) -> None:
        if self.model is None or not self.video_frames:
            return

        self._set_enhanced_fps_display(None)
        total = len(self.video_frames)
        progress = QtWidgets.QProgressDialog("Preparing full-video inference...", "Cancel", 0, total, self)
        progress.setWindowTitle("Processing Video")
        progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        def _progress(done: int, all_count: int, phase: str) -> bool:
            # Keep UI responsive during long processing and allow cooperative cancellation.
            progress.setMaximum(max(1, int(all_count)))
            progress.setLabelText(phase)
            progress.setValue(max(0, min(int(done), int(all_count))))
            QtWidgets.QApplication.processEvents()
            return not progress.wasCanceled()

        try:
            t0 = time.perf_counter()
            model_win = _normalize_odd_window_size(
                getattr(self.model, "win", WINDOW_SIZE),
                minimum=1,
                fallback=WINDOW_SIZE,
            )
            with self._busy_cursor():
                output = process_full_video(
                    model=self.model,
                    frames=self.video_frames,
                    model_in_ch=self._current_model_in_ch(),
                    postprocess=self._collect_video_postprocess_options(),
                    stabilization=self._collect_stabilization_options(),
                    batch_size=int(self.video_batch_size.value()),
                    win=model_win,
                    device=DEVICE,
                    progress_callback=_progress,
                )
            process_elapsed_s = max(time.perf_counter() - t0, 1e-6)
        except Exception as exc:
            if "canceled" in str(exc).lower():
                self.statusBar().showMessage("Full-video processing canceled", 4000)
            else:
                QtWidgets.QMessageBox.critical(self, "Full-video inference error", str(exc))
            return
        finally:
            progress.close()

        self.last_video_output = output
        self.last_video_codec = self.video_codec.text().strip()[:4] or "mp4v"
        self._update_action_states()
        out_n = int(output.input_frames.shape[0]) if output.input_frames.ndim == 3 else 0
        enhanced_fps = (float(out_n) / process_elapsed_s) if out_n > 0 else None
        self._set_enhanced_fps_display(enhanced_fps, mode="full-video")

        selected_idx = int(self.center_slider.value()) if self.video_frames else 0
        if output.prediction_stabilized.shape[0] > 0:
            selected_idx = int(np.clip(selected_idx, 0, output.prediction_stabilized.shape[0] - 1))
            self.panel_final.set_image(output.prediction_stabilized[selected_idx], normalize=False)
            self.panel_raw.set_image(output.prediction_final[selected_idx], normalize=False)
            self.panel_input.set_image(output.input_frames[selected_idx], normalize=False)
            self.panel_diff.set_image(
                np.abs(output.prediction_stabilized[selected_idx] - output.input_frames[selected_idx]),
                normalize=True,
            )
            self._update_video_summary_gain_panel(output, selected_idx)
            self._load_video_compare_output(output, selected_idx)

        b = output.temporal_before
        a = output.temporal_after
        imp = output.temporal_improvement
        diag_lines = [
            "Full-video processing complete.",
            f"Frames: {output.input_frames.shape[0]} | FPS: {self.video_fps:.2f}",
            f"Enhanced stream FPS (processing): {enhanced_fps:.2f}" if enhanced_fps is not None else "Enhanced stream FPS (processing): n/a",
            f"MAD: {b.get('temporal_mad_mean', float('nan')):.6f} -> {a.get('temporal_mad_mean', float('nan')):.6f}",
            (
                "Depth profile L1: "
                f"{b.get('temporal_profile_l1_mean', float('nan')):.6f} -> "
                f"{a.get('temporal_profile_l1_mean', float('nan')):.6f}"
            ),
            f"MAD delta: {imp.get('temporal_mad_mean_delta', float('nan')):.6f}",
            f"Profile delta: {imp.get('temporal_profile_l1_mean_delta', float('nan')):.6f}",
            "",
            "Use 'Save corrected video' to export the stabilized result.",
        ]
        self.diag_text.setPlainText("\n".join(diag_lines))
        self.tabs.setCurrentWidget(self.video_tab)
        if enhanced_fps is not None:
            self.statusBar().showMessage(f"Full-video processing complete ({enhanced_fps:.2f} FPS)", 5000)
        else:
            self.statusBar().showMessage("Full-video processing complete", 5000)

    def _load_video_compare_output(self, output: VideoInferenceOutput, frame_index: int = 0) -> None:
        total = int(output.input_frames.shape[0]) if output.input_frames.ndim == 3 else 0
        if total <= 0:
            self.video_before_panel.clear_image("No video data")
            self.video_after_panel.clear_image("No video data")
            self._clear_gain_panel(self.video_gain_panel, "Gain map (stabilized)", "No gain data")
            self.video_frame_slider.setRange(0, 0)
            self.video_frame_label.setText("Frame 0 / 0")
            return

        idx = int(np.clip(frame_index, 0, total - 1))
        self.video_frame_slider.blockSignals(True)
        self.video_frame_slider.setRange(0, total - 1)
        self.video_frame_slider.setValue(idx)
        self.video_frame_slider.blockSignals(False)
        self._set_video_compare_frame(idx)

    def _set_video_compare_frame(self, frame_index: int) -> None:
        if self.last_video_output is None:
            return
        total = int(self.last_video_output.input_frames.shape[0])
        if total <= 0:
            return
        idx = int(np.clip(frame_index, 0, total - 1))
        self.video_compare_index = idx

        before = self.last_video_output.input_frames[idx]
        after = self.last_video_output.prediction_stabilized[idx]
        self.video_before_panel.set_image(before, normalize=False)
        self.video_after_panel.set_image(after, normalize=False)
        gain_frame: Optional[np.ndarray] = None
        if getattr(self.last_video_output, "gain_stabilized", None) is not None:
            gain_frame = self.last_video_output.gain_stabilized[idx]
        elif getattr(self.last_video_output, "gain_raw", None) is not None:
            gain_frame = self.last_video_output.gain_raw[idx]
        if not self._is_gain_map_display_enabled():
            self._clear_gain_panel(self.video_gain_panel, "Gain map (stabilized)", "Gain map display disabled")
        elif gain_frame is not None:
            gain_vis, gain_title = self._prepare_gain_map_display(
                gain_frame,
                title_prefix="Gain map (stabilized)",
            )
            self.video_gain_panel.title_label.setText(gain_title)
            self.video_gain_panel.set_image(gain_vis, normalize=False)
        else:
            self._clear_gain_panel(self.video_gain_panel, "Gain map (stabilized)", "No gain map available")
        self.video_frame_label.setText(f"Frame {idx + 1} / {total}")

    def _on_video_frame_slider_changed(self, value: int) -> None:
        self._set_video_compare_frame(int(value))

    def _toggle_video_playback(self) -> None:
        if self.last_video_output is None:
            return
        if self.video_compare_timer.isActive():
            self.video_compare_timer.stop()
            self.video_play_button.setText("Play")
            return
        fps = float(self.video_fps) if self.video_fps > 0 else 25.0
        interval_ms = max(10, int(round(1000.0 / fps)))
        self.video_compare_timer.start(interval_ms)
        self.video_play_button.setText("Pause")

    def _stop_video_playback(self) -> None:
        if self.video_compare_timer.isActive():
            self.video_compare_timer.stop()
        if hasattr(self, "video_play_button"):
            self.video_play_button.setText("Play")
        if self.last_video_output is not None:
            self._set_video_compare_frame(self.video_frame_slider.value())

    def _on_video_timer_tick(self) -> None:
        if self.last_video_output is None:
            self._stop_video_playback()
            return
        total = int(self.last_video_output.input_frames.shape[0])
        if total <= 0:
            self._stop_video_playback()
            return
        next_idx = (self.video_frame_slider.value() + 1) % total
        self.video_frame_slider.setValue(next_idx)

    def _render_result(self, result: InferenceResult) -> None:
        self.panel_input.set_image(result.center)
        self.panel_raw.set_image(result.prediction_raw)
        self.panel_final.set_image(result.prediction_final)
        self.panel_diff.set_image(result.abs_diff, normalize=True)
        # Track how the current input was assembled so diagnostics stay interpretable.
        context_labels = {
            "none": "none",
            "video_bad_window": "video window (all bad frames)",
            "raw_frames": "selected frames as-is",
            "paired_train_style": "paired train-style (good neighbors + bad center)",
        }
        context_label = context_labels.get(self.input_context_mode, self.input_context_mode)

        raw_gain, gain_train_vis_span = self._update_single_gain_panel(result)
        gain_inside_std: Optional[float] = None

        metrics = [
            f"Latency: {result.elapsed_ms:.1f} ms",
            f"Input mean/std: {result.stats['input_mean']:.4f} / {result.stats['input_std']:.4f}",
            f"Output mean/std: {result.stats['output_mean']:.4f} / {result.stats['output_std']:.4f}",
            f"Mean abs delta: {result.stats['mean_abs_delta']:.4f}",
            f"Max abs delta: {result.stats['max_abs_delta']:.4f}",
            f"Input context: {context_label}",
        ]
        if raw_gain is not None:
            inside_mask = (result.center > 0.02)
            gain_inside_std = float(np.std(raw_gain[inside_mask])) if np.any(inside_mask) else float(np.std(raw_gain))
            metrics.extend(
                [
                    f"Gain raw min/max: {float(raw_gain.min()):.4f} / {float(raw_gain.max()):.4f}",
                    f"Gain train-vis span (p95-p5): {gain_train_vis_span:.4f}",
                    f"Gain inside-cone std: {gain_inside_std:.4f}",
                ]
            )
        metrics.extend(
            [
                "",
                "Settings:",
                f"  gain_amp={self.gain_amp.value():.2f}",
                f"  gain_gamma={self.gain_gamma.value():.2f}",
                f"  blend_to_gain={self.blend.value():.2f}",
                f"  gain_geometry={self.gain_geometry.currentText().lower()}",
                f"  suppress_residual={self.suppress_residual.isChecked()}",
                "",
                f"Aux maps: {', '.join(result.aux_maps.keys()) if result.aux_maps else 'none'}",
            ]
            )
        if (
            raw_gain is not None
            and gain_train_vis_span is not None
            and gain_train_vis_span < GAIN_AUTO_VIS_SPAN_THRESHOLD
            and self.input_context_mode != "paired_train_style"
        ):
            metrics.extend(
                [
                    "",
                    "Low gain-map contrast detected for this input context.",
                    "For model-vs-training comparison, use 5-frames mode and enable paired good context.",
                ]
            )
        if (
            raw_gain is not None
            and self.model_meta is not None
            and self.model_meta.get("model_kind") == "geogain"
            and self.model_meta.get("state_source") == "ema_G"
            and gain_inside_std is not None
        ):
            if gain_inside_std < 0.02:
                metrics.extend(
                    [
                        "",
                        "GeoGain EMA output appears very smooth/flat.",
                        "Try unchecking 'Prefer EMA weights' and reload the checkpoint.",
                    ]
                )
        if result.stats["mean_abs_delta"] < 0.003:
            metrics.extend(
                [
                    "",
                    "Note: output is very close to input (near-identity behavior).",
                    "Try higher gain_amp/blend or verify checkpoint/domain compatibility.",
                ]
            )
        self.diag_text.setPlainText("\n".join(metrics))
        self.tabs.setCurrentWidget(self.result_tab)

    def _save_png(self) -> None:
        if self.last_result is None:
            return

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save corrected frame",
            "corrected_frame.png",
            "PNG files (*.png)",
        )
        if not path:
            return

        arr = to_uint8_image(self.last_result.prediction_final, normalize=False)
        ok = cv2.imwrite(path, arr)
        if not ok:
            QtWidgets.QMessageBox.critical(self, "Save error", "Could not write PNG file.")
            return
        self.statusBar().showMessage(f"Saved: {path}", 4000)

    def _save_video(self) -> None:
        if self.last_video_output is None:
            return

        suggested = "corrected_video.mp4"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save corrected video",
            suggested,
            "Video files (*.mp4 *.avi *.mov *.mkv)",
        )
        if not path:
            return

        codec_pref = self.video_codec.text().strip()[:4] or "mp4v"
        fps = float(self.video_fps) if self.video_fps > 0 else 25.0
        try:
            with self._busy_cursor():
                used_codec = write_gray_video(
                    path,
                    self.last_video_output.prediction_stabilized,
                    fps=fps,
                    codec=codec_pref,
                )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save video error", str(exc))
            return

        self.last_video_codec = used_codec
        self.statusBar().showMessage(f"Saved video: {path} (codec={used_codec})", 5000)
        current = self.diag_text.toPlainText().strip()
        extra = f"\nSaved output: {path}\nCodec: {used_codec}"
        self.diag_text.setPlainText((current + extra).strip())

    def _save_bundle(self) -> None:
        if self.last_result is None:
            return

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save diagnostics bundle",
            "inference_diagnostics.npz",
            "NumPy archive (*.npz)",
        )
        if not path:
            return

        bundle = {
            "center": self.last_result.center,
            "prediction_raw": self.last_result.prediction_raw,
            "prediction_final": self.last_result.prediction_final,
            "abs_diff": self.last_result.abs_diff,
        }
        for key, value in self.last_result.aux_maps.items():
            bundle[f"aux_{key}"] = value
        gain_raw = self.last_result.aux_maps.get("gain")
        if gain_raw is not None:
            gain_train_vis, gain_span, gmin, gmax = self._gain_train_vis_stats(gain_raw)
            bundle["aux_gain_train_vis"] = gain_train_vis
            bundle["aux_gain_auto_vis"] = normalize_gain_auto_vis_np(gain_raw)
            bundle["aux_gain_vis_range"] = np.array([gmin, gmax], dtype=np.float32)
            bundle["aux_gain_train_vis_span_p95_p5"] = np.array(
                [gain_span],
                dtype=np.float32,
            )

        np.savez_compressed(path, **bundle)
        self.statusBar().showMessage(f"Saved: {path}", 4000)

APP_STYLE = """
QMainWindow {
    background: #eef2f7;
}
QGroupBox {
    font-weight: 600;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 6px;
    background: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    padding: 7px 10px;
    border-radius: 4px;
    border: 1px solid #94a3b8;
    background: #f8fafc;
}
QPushButton:hover {
    background: #e2e8f0;
}
QPushButton#primaryButton {
    background: #0f6cbd;
    border: 1px solid #0f6cbd;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#primaryButton:hover {
    background: #0d5eaa;
}
QPlainTextEdit#infoText {
    background: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
}
QPlainTextEdit#diagText {
    background: #0f172a;
    color: #dbeafe;
    border: 1px solid #334155;
}
QGroupBox#postGroup QLabel,
QGroupBox#postGroup QCheckBox,
QGroupBox#postGroup QComboBox,
QGroupBox#postGroup QSpinBox,
QGroupBox#postGroup QDoubleSpinBox,
QGroupBox#postGroup QLineEdit {
    font-size: 13px;
}
QGroupBox#postGroup QComboBox,
QGroupBox#postGroup QSpinBox,
QGroupBox#postGroup QDoubleSpinBox,
QGroupBox#postGroup QLineEdit {
    min-height: 28px;
}
QGroupBox#postGroup QScrollArea {
    border: none;
    background: transparent;
}
"""


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(APP_STYLE)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)

    icon_path = find_app_icon()
    if icon_path is not None:
        app.setWindowIcon(QtGui.QIcon(str(icon_path)))

    win = InferenceWindow()
    if icon_path is not None:
        win.setWindowIcon(QtGui.QIcon(str(icon_path)))
    win.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
